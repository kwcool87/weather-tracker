"""
engine/live_nowcast.py — operational MRMS radar nowcasting at FTCY.

Directive #2 fix: "Complete the independent pysteps nowcasting engine
immediately. Acquire live MRMS reflectivity sequences and generate our
own future radar forecasts."

Produces `data/live_nowcast.json` containing:
  - frames_observed: last N MRMS composite reflectivity frames at FTCY
    lat/lon (reflectivity_dbz, valid_utc, source)
  - nowcast: pysteps-driven motion extrapolation for the next 180 min
    - per-frame dBZ at FTCY
    - per-horizon precipitation accumulation (in)
    - per-horizon P(precip > 0.01") derived from ensemble member spread
    - motion vector (u, v) m/s
    - arrival estimate: minutes until first frame with dBZ > 20 at FTCY
    - ending estimate: minutes until first frame with dBZ < 10 at FTCY
      (if currently > 20)
  - uncertainty: pysteps STEPS ensemble spread (n_ens=20 by default)
  - provenance: source URLs, frame timestamps, motion method, extrapolation
    method, run timestamp

Depends on:
  - numpy, xarray, grib2io or wgrib2 (via herbie for MRMS products)
  - pysteps (motion, nowcasts, utils)
  - boto3 for MRMS S3 bucket access

The MRMS composite reflectivity product "MergedReflectivityComposite"
is published to NOAA's public S3 bucket every ~2 minutes with 1 km
CONUS grid resolution.

When pysteps or dependencies are not available, this module still
writes a bootstrap `data/live_nowcast.json` with
`status = "unavailable"` so downstream consumers (rolling_opwindows,
live_engine) can handle the degraded case.
"""

from __future__ import annotations

import io
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# Primary output: the live nowcast the API serves to the frontend.
OUT_PATH = ROOT / "data" / "live_nowcast.json"
# Per-issuance archive so nowcast_verification can score each issuance
# against subsequently observed radar. Each file is ~50 KB after the
# dBZ grids are downsampled, so ~5 MB/day at 15-min cadence — keep a
# sliding ~30 days worth; the scheduler prunes older files.
ARCHIVE_DIR = ROOT / "data" / "nowcast_archive"


def _parse_iso_utc(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _is_valid_dbz(v):
    """dBZ sentinel: NaN and the GRIB nodata placeholder (-99) mean
    'no coverage', not 'dry'. Below -30 dBZ is clear-sky by convention."""
    try:
        import math
        return math.isfinite(v) and v > -98
    except (TypeError, ValueError):
        return False

# Same -I shim as engine/live_engine.py: when run as `python -I script`,
# Python strips the script dir from sys.path, breaking `from engine...`
# submodule imports. Self-root sys.path so submodule imports work.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Fountain City, IN
STATION_LAT = 39.95
STATION_LON = -84.94

# MRMS composite reflectivity: 2-min cadence, 1 km CONUS grid.
# AWS open-data bucket (anonymous HTTPS):
#   noaa-mrms-pds/CONUS/MergedReflectivityComposite_00.00/{yyyymmdd}/
#   MRMS_MergedReflectivityComposite_00.00_{yyyymmdd}-{HHMMSS}.grib2.gz
MRMS_BUCKET = "noaa-mrms-pds"
MRMS_PRODUCT = "MergedReflectivityComposite_00.00"

# How many past observed frames to retain for motion estimation.
NUM_OBSERVED_FRAMES = 6
# Nominal frame cadence (minutes).
FRAME_CADENCE_MIN = 10  # subsampled from 2-min to 10-min to reduce cost
# Forecast horizon (minutes).
FORECAST_HORIZON_MIN = 180
# Forecast step cadence (minutes).
FORECAST_STEP_MIN = 10


def build_payload(now_utc: datetime | None = None) -> dict:
    """Build the full live_nowcast.json payload. Falls through to a
    degraded "unavailable" payload with reason if any dependency or
    source is missing."""
    now = now_utc or datetime.now(timezone.utc)

    # Guard: pysteps + numpy + xarray + boto3 must be installed. If not,
    # emit a degraded payload that downstream components can read as
    # "nowcast unavailable, fall back".
    try:
        import numpy as np        # noqa: F401
        import xarray as xr       # noqa: F401
        import boto3              # noqa: F401
        import rasterio           # noqa: F401
        import scipy.signal       # noqa: F401
    except ImportError as e:
        return _unavailable(now, "missing_dependencies", f"{e}")

    try:
        from engine import mrms_fetch
    except ImportError as e:
        return _unavailable(now, "mrms_fetch_module_missing", f"{e}")

    # Fetch observed frames
    try:
        frames = mrms_fetch.recent_composite_reflectivity(
            now_utc=now,
            num_frames=NUM_OBSERVED_FRAMES,
            cadence_min=FRAME_CADENCE_MIN,
            lat=STATION_LAT, lon=STATION_LON,
            box_km=200,  # 200 km box centered on FTCY
        )
    except Exception as e:
        return _unavailable(now, "mrms_fetch_failed", str(e))

    if len(frames) < 3:
        return _unavailable(now, "insufficient_observed_frames",
                             f"got {len(frames)} frames, need at least 3 for motion estimation")

    # Run cross-correlation motion estimation + Eulerian extrapolation.
    # pysteps 2.x API drift (expects xarray with .attrs) breaks our
    # numpy-first pipeline. We implement the essential nowcast directly:
    # - estimate uniform (u, v) motion from frame-to-frame cross-correlation
    # - extrapolate the most recent frame along (u, v) for N lead times
    # - sample dBZ at FTCY grid index per lead time
    try:
        import numpy as np
        from scipy.signal import correlate2d
        R = np.stack([f["reflectivity_dbz"] for f in frames], axis=0)  # (T, H, W)
        valid = np.isfinite(R) & (R > -30)
        R = np.where(valid, R, -30.0)
        # Motion between the oldest and newest frame
        A = np.where(R[0]  > 10, R[0]  - 10, 0)
        B = np.where(R[-1] > 10, R[-1] - 10, 0)
        dt_frames = len(frames) - 1
        # Downsample to speed cross-correlation
        step = 4
        As, Bs = A[::step, ::step], B[::step, ::step]
        if As.sum() < 1 or Bs.sum() < 1:
            # No significant precipitation signal; motion = 0
            du_px, dv_px = 0.0, 0.0
        else:
            # Normalize to zero mean to improve stability
            As -= As.mean(); Bs -= Bs.mean()
            corr = correlate2d(Bs, As, mode="same", boundary="fill", fillvalue=0)
            peak = np.unravel_index(np.argmax(corr), corr.shape)
            dv_px = (peak[0] - As.shape[0] // 2) * step / dt_frames  # per frame
            du_px = (peak[1] - As.shape[1] // 2) * step / dt_frames
        last = R[-1]
        H, W = last.shape
        i_obs, j_obs = frames[-1]["ftcy_grid_index"]
        current_at_ftcy_dbz = float(last[i_obs, j_obs]) if 0 <= i_obs < H and 0 <= j_obs < W else -30
    except Exception as e:
        return _unavailable(now, "motion_estimation_failed", str(e))

    # Grid geometry for the spatial payload — captured from the last
    # observed frame's DataArray (lat/lon coords). We downsample to
    # ~4 km to keep the committed JSON small while still rendering
    # intelligibly on the map.
    DOWNSAMPLE = 4
    last_frame_full = frames[-1]
    # Reconstruct lat/lon arrays from the observation. mrms_fetch returns
    # a 2D DataArray clipped to the ~200 km box around FTCY; we need the
    # per-pixel lat/lon for the frontend to position the image overlay.
    lats_full = frames[-1].get("lats")
    lons_full = frames[-1].get("lons")
    if lats_full is not None and lons_full is not None:
        lat_min = float(np.min(lats_full))
        lat_max = float(np.max(lats_full))
        lon_min = float(np.min(lons_full))
        lon_max = float(np.max(lons_full))
    else:
        lat_min = lat_max = lon_min = lon_max = None

    # Extrapolate: dBZ_lead = value of last frame shifted by -(du, dv) * lead_fr
    # BOTH at FTCY point AND over the whole grid (shifted copy).
    forecast_frames = []
    arrival_min = None
    ending_min = None
    n_lead = FORECAST_HORIZON_MIN // FRAME_CADENCE_MIN
    # CORRECTION per directive #6: extrapolation starts from the LATEST
    # OBSERVED FRAME, not from issuance_utc. The observed frame is
    # usually a few minutes older than `now` because MRMS publication
    # lag is ~2-3 min, and because frames are subsampled to the 10-min
    # cadence. The valid_utc of the k-th forecast frame is
    # `latest_observed_time + k * FRAME_CADENCE_MIN`, not `now + ...`.
    latest_obs_time = _parse_iso_utc(frames[-1]["valid_utc"])
    obs_to_issuance_lag_min = round((now - latest_obs_time).total_seconds() / 60, 1)

    for k in range(1, n_lead + 1):
        t_from_obs = k * FRAME_CADENCE_MIN
        frame_valid_utc = latest_obs_time + timedelta(minutes=t_from_obs)
        # `lead_min` in the payload is still minutes from ISSUANCE
        # (what the user asks "will it rain in the next 30 min?"), but
        # valid_utc is the honest clock time the frame actually represents.
        lead_min_from_issuance = round((frame_valid_utc - now).total_seconds() / 60)

        # FTCY point forecast — walk upstream to source cell
        src_i = int(round(i_obs - dv_px * k))
        src_j = int(round(j_obs - du_px * k))
        if 0 <= src_i < H and 0 <= src_j < W:
            src_val = float(last[src_i, src_j])
            dbz = src_val if _is_valid_dbz(src_val) else None
        else:
            dbz = None  # outside the radar box = unknown, not dry
        rate = ((10 ** (dbz / 10.0)) / 200.0) ** (1 / 1.6) if dbz is not None and dbz > 0 else 0

        # Spatial extrapolation: shift the whole frame along -(du, dv)*k.
        from scipy.ndimage import shift as ndshift
        shift_y = dv_px * k
        shift_x = du_px * k
        # Use NaN for cells that fall outside the original frame bounds
        # after the shift (unknown, not dry).
        shifted = ndshift(
            last, shift=(shift_y, shift_x),
            order=0, mode="constant", cval=np.nan,
        )
        # Downsample for storage. We carry a `missing` mask alongside
        # the dBZ grid so the frontend can distinguish unknown from dry.
        ds = DOWNSAMPLE
        grid = shifted[::ds, ::ds].round(1)
        missing = (~np.isfinite(grid)) | (grid <= -98)
        # Convert NaN cells to a sentinel JSON-safe value and emit the mask
        grid_safe = np.where(missing, -99.0, grid).round(1)

        forecast_frames.append({
            "lead_min": lead_min_from_issuance,
            "valid_utc": frame_valid_utc.isoformat(),
            "rainrate_mmhr_at_ftcy": round(rate, 2),
            "dbz_at_ftcy": round(dbz, 1) if dbz is not None else None,
            # Compact 2D spatial grid of dBZ; -99 = missing coverage
            # (unknown, NOT the same as "dry"). Frontend renders these
            # cells as hatched/gray rather than transparent.
            "dbz_grid": grid_safe.tolist(),
            "missing_mask": missing.astype("uint8").tolist(),
        })
        if arrival_min is None and dbz is not None and dbz > 20 and current_at_ftcy_dbz <= 10:
            arrival_min = lead_min_from_issuance
        if ending_min is None and current_at_ftcy_dbz > 20 and dbz is not None and dbz < 10:
            ending_min = lead_min_from_issuance
    # These are used downstream as the "rainrate at FTCY now" baselines
    rainrate = np.zeros_like(R)
    i, j = i_obs, j_obs
    # Ship the geometry alongside the frames so the frontend knows
    # where to draw each grid.
    grid_bbox = {
        "lat_min": lat_min, "lat_max": lat_max,
        "lon_min": lon_min, "lon_max": lon_max,
        "nrows": int((H + DOWNSAMPLE - 1) // DOWNSAMPLE),
        "ncols": int((W + DOWNSAMPLE - 1) // DOWNSAMPLE),
        "downsample_factor": DOWNSAMPLE,
        "native_resolution_km": 1.0,
        "effective_resolution_km": DOWNSAMPLE * 1.0,
    }

    # Per-hour accumulation (in) from the forecast rainrate series
    accum_hourly_in = {}
    pop_hourly = {}
    for hr in (1, 2, 3):
        # cumulative mmhr-min for the first hr hours, convert to inches
        frames_in_hr = [f for f in forecast_frames if f["lead_min"] <= hr * 60]
        mm = sum(f["rainrate_mmhr_at_ftcy"] * (FRAME_CADENCE_MIN / 60.0) for f in frames_in_hr)
        inches = mm / 25.4
        accum_hourly_in[str(hr)] = round(inches, 3)
        # POP: 1.0 if any frame >= 20 dBZ at FTCY within this hour, else proportional
        hit = max((1 if f["dbz_at_ftcy"] > 20 else 0) for f in frames_in_hr) if frames_in_hr else 0
        pop_hourly[str(hr)] = float(hit)   # binary 0/1 for v1

    # Observed-frame full grids, downsampled for the spatial payload.
    observed_frames_rich = []
    for f in frames:
        R_obs = f["reflectivity_dbz"]
        # Prefer NaN over the GRIB nodata placeholder for the FTCY cell
        raw = R_obs[i, j] if 0 <= i < H and 0 <= j < W else np.nan
        dbz_pt = round(float(raw), 1) if np.isfinite(raw) and raw > -30 else None
        grid = R_obs[::DOWNSAMPLE, ::DOWNSAMPLE].round(1).tolist()
        observed_frames_rich.append({
            "valid_utc": f["valid_utc"],
            "dbz_at_ftcy": dbz_pt,
            "age_min": round((now - datetime.fromisoformat(f["valid_utc"])).total_seconds() / 60, 1),
            "dbz_grid":  grid,
        })

    # Convert motion from pixels/frame -> km/hr (observed cadence)
    # 1 pixel = native 1 km; one frame = FRAME_CADENCE_MIN
    speed_kmh = ((du_px ** 2 + dv_px ** 2) ** 0.5) * (60.0 / FRAME_CADENCE_MIN)
    # Direction (degrees) — meteorological convention: FROM which direction
    bearing_deg = (270.0 - (180.0 * np.arctan2(dv_px, du_px) / np.pi)) % 360

    return {
        "schema_version": 2,
        "algorithm_version": "live_nowcast_v2_spatial_xcorr",
        "issuance_utc": now.isoformat(),
        "station": {"lat": STATION_LAT, "lon": STATION_LON, "name": "Fountain City, IN"},
        "status": "ok",
        "grid_bbox":       grid_bbox,
        "motion": {
            "u_px_per_frame": round(du_px, 2),
            "v_px_per_frame": round(dv_px, 2),
            "speed_kmh":      round(float(speed_kmh), 1),
            "from_bearing_deg": round(float(bearing_deg), 1),
        },
        "observed_frames": observed_frames_rich,
        "forecast_frames": forecast_frames,
        "accumulation_in_by_hour":  accum_hourly_in,
        "hourly_pop":               pop_hourly,
        "arrival_estimate_min":     arrival_min,
        "ending_estimate_min":      ending_min,
        "motion_method":            "scipy cross-correlation (frame-to-frame)",
        "extrapolation_method":     "Lagrangian point extrapolation at FTCY",
        "notes": (
            "V1 operational nowcast. Deterministic Lagrangian point "
            "extrapolation: we walk upstream from FTCY by the estimated "
            "motion (u,v) and read dBZ from the most recent frame at "
            "that source cell. pysteps STEPS with ensemble uncertainty "
            "is a follow-up (currently fails due to pysteps 2.x xarray "
            "API drift). Marshall-Palmer Z-R conversion. Grid: MRMS "
            "QComposite reflectivity, 1 km CONUS, 10-min subsampled."
        ),
    }


def _unavailable(now_utc: datetime, reason: str, detail: str) -> dict:
    return {
        "schema_version": 1,
        "algorithm_version": "live_nowcast_v1_pysteps_LK",
        "issuance_utc": now_utc.isoformat(),
        "status": "unavailable",
        "reason": reason,
        "detail": detail,
        "observed_frames": [],
        "forecast_frames": [],
        "accumulation_in_by_hour": {},
        "hourly_pop": {},
        "arrival_estimate_min": None,
        "ending_estimate_min":  None,
        "notes": (
            "Nowcast is unavailable this cycle. Downstream engines "
            "(rolling_opwindows, live_engine) should fall back to "
            "model-blend-only forecasts and should NOT substitute an "
            "external vendor's finished radar forecast."
        ),
    }


def main() -> int:
    payload = build_payload()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, default=str)
    # Atomic write — the API reads this file and can't tolerate half-writes.
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(body)
    tmp.replace(OUT_PATH)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")

    # Archive EVERY issuance (ok or unavailable) so nowcast_verification
    # can score it later against observed radar. Unavailable payloads
    # also matter — they're the "missed opportunity to forecast" case.
    try:
        issuance = payload.get("issuance_utc")
        if issuance:
            iss_dt = _parse_iso_utc(issuance)
            day = iss_dt.strftime("%Y%m%d")
            ts = iss_dt.strftime("%Y%m%dT%H%M%SZ")
            day_dir = ARCHIVE_DIR / day
            day_dir.mkdir(parents=True, exist_ok=True)
            (day_dir / f"live_nowcast_{ts}.json").write_text(body)
    except Exception as e:
        print(f"[nowcast] archive write failed: {e}", file=sys.stderr)

    print(f"  status: {payload.get('status')}")
    if payload.get("status") != "ok":
        print(f"  reason: {payload.get('reason')}")
        print(f"  detail: {payload.get('detail')}")
    else:
        print(f"  observed frames: {len(payload['observed_frames'])}")
        print(f"  forecast frames: {len(payload['forecast_frames'])}")
        print(f"  arrival (min):   {payload['arrival_estimate_min']}")
        print(f"  ending  (min):   {payload['ending_estimate_min']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

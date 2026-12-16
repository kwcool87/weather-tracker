"""
nexrad_pilot.py — fetch MRMS reflectivity composite for a target UTC
hour, extrapolate motion with pysteps, extract station-point rain-rate
forecasts, and compare against IEM gauge truth.

This is the EXECUTION script for the NEXRAD nowcasting pilot that
backtest/nexrad_nowcast.py set up infrastructure for.

Called via the dedicated nexrad-pilot.yml workflow which installs
pysteps + pyproj + xarray + cfgrib + rasterio.

Procedure for one issuance_time T:
  1. Fetch 4 MRMS reflectivity composite frames at T-15, T-10, T-5, T
     from noaa-mrms-pds (5-min cadence).
  2. Stack into 3D array (time, lat, lon). Mask NaNs.
  3. Use pysteps.motion.dense_lucaskanade for motion vectors.
  4. pysteps.nowcasts.extrapolation.forecast() → forecast reflectivity
     at T+5, T+10, ..., T+180 min.
  5. For each horizon (30m, 60m, 120m, 180m), extract station-point
     reflectivity at the station's lat/lon via nearest-grid lookup.
  6. Convert to rain rate via Marshall-Palmer, accumulate over horizon.
  7. Compare against IEM gauge p01i in the corresponding window.

Writes:
  backtest/nexrad_pilot_results.jsonl  — per (issuance, station, horizon)

Known limits:
  - MRMS retention on AWS Open Data is ~45 days; pilot must target
    recent data.
  - 5-min cadence means 36 frames over the forecast window — some
    may be missing. Skip frames; interpolate internally if needed.
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "nexrad_pilot_results.jsonl"


def _probe_pysteps() -> bool:
    """Check pysteps is installed."""
    try:
        import pysteps          # noqa: F401
        import pyproj           # noqa: F401
        import numpy            # noqa: F401
        return True
    except ImportError:
        return False


def _available_mrms_frames(center_utc: datetime, span_minutes: int,
                             step_min: int = 5) -> list[datetime]:
    """Return list of 5-minute frame timestamps spanning the window
    around center_utc (±span_minutes/2). MRMS publishes every 2 or
    5 minutes depending on product."""
    half = span_minutes // 2
    frames = []
    t = center_utc - timedelta(minutes=half)
    while t <= center_utc + timedelta(minutes=half):
        # Round to nearest 5-minute boundary
        aligned = t.replace(minute=(t.minute // step_min) * step_min,
                              second=0, microsecond=0)
        if not frames or frames[-1] != aligned:
            frames.append(aligned)
        t += timedelta(minutes=step_min)
    return frames


def _list_day_keys(day: datetime) -> list[tuple[str, datetime]]:
    """List every MRMS reflectivity key for a given UTC day with its
    parsed timestamp. Returns (key, ts) pairs sorted by time."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    from backtest.nexrad_nowcast import (
        REFLECTIVITY_PRODUCT, mrms_reflectivity_prefix, parse_mrms_key_timestamp,
    )

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    prefix = mrms_reflectivity_prefix(day)
    paginator = s3.get_paginator("list_objects_v2")
    out: list[tuple[str, datetime]] = []
    for page in paginator.paginate(Bucket="noaa-mrms-pds", Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            ts = parse_mrms_key_timestamp(key)
            if ts is not None:
                out.append((key, ts))
    out.sort(key=lambda kv: kv[1])
    return out


def _fetch_reflectivity_frame_near(ts: datetime,
                                     day_keys: list[tuple[str, datetime]],
                                     max_slack_seconds: int = 300
                                     ) -> tuple[datetime, bytes] | None:
    """Fetch and gunzip one MRMS reflectivity composite GRIB2 whose
    timestamp is closest to ts within ±max_slack_seconds. Returns
    (actual_ts, raw_grib_bytes) or None if nothing matches."""
    import boto3
    import gzip, io
    from botocore import UNSIGNED
    from botocore.config import Config
    from backtest.nexrad_nowcast import pick_nearest_key, parse_mrms_key_timestamp

    key = pick_nearest_key(day_keys, ts, max_slack_seconds=max_slack_seconds)
    if key is None:
        return None
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    try:
        r = s3.get_object(Bucket="noaa-mrms-pds", Key=key)
        gz_bytes = r["Body"].read()
    except Exception:
        return None
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes)) as f:
            data = f.read()
    except Exception:
        return None
    actual = parse_mrms_key_timestamp(key)
    if actual is None:
        actual = ts
    return actual, data


def main():
    if not _probe_pysteps():
        print("[nexrad_pilot] pysteps/pyproj not available; "
              "install with: pip install pysteps pyproj")
        sys.exit(2)

    # Target issuance: --issuance "2025-12-14T02:00" (UTC) overrides;
    # otherwise most recent 5-min boundary minus 30-min safety margin.
    issuance_arg = None
    for i, a in enumerate(sys.argv):
        if a == "--issuance" and i + 1 < len(sys.argv):
            issuance_arg = sys.argv[i + 1]
        elif a.startswith("--issuance="):
            issuance_arg = a.split("=", 1)[1]
    if issuance_arg:
        issuance = datetime.fromisoformat(issuance_arg)
        if issuance.tzinfo is None:
            issuance = issuance.replace(tzinfo=timezone.utc)
    else:
        now = datetime.now(timezone.utc)
        issuance = now.replace(minute=(now.minute // 5) * 5,
                                 second=0, microsecond=0)
        issuance -= timedelta(minutes=30)
    print(f"[nexrad_pilot] issuance UTC: {issuance.isoformat()}")

    # List every MRMS reflectivity key for the target UTC day(s) once,
    # then pick the ones closest to each desired 5-minute boundary.
    # MRMS files land at irregular ~2-min cadence.
    day_keys = _list_day_keys(issuance)
    # Cover the case where the input window crosses midnight UTC
    prev_day = issuance - timedelta(hours=12)
    if prev_day.date() != issuance.date():
        day_keys = _list_day_keys(prev_day) + day_keys
    print(f"[nexrad_pilot] discovered {len(day_keys)} MRMS reflectivity keys "
          f"for target day(s)")

    target_frames = _available_mrms_frames(issuance, span_minutes=20)
    print(f"[nexrad_pilot] attempting {len(target_frames)} input frames "
          f"(list-and-pick-nearest)")

    fetched: dict[datetime, bytes] = {}
    for desired in target_frames:
        result = _fetch_reflectivity_frame_near(desired, day_keys,
                                                  max_slack_seconds=180)
        if result is not None:
            actual_ts, data = result
            fetched[actual_ts] = data
    good = sorted(fetched.keys())
    missing = [ts for ts in target_frames
                if min((abs((ts - a).total_seconds()) for a in fetched)
                       or [999]) > 180]
    print(f"[nexrad_pilot] fetched {len(good)}, missing {len(missing)}")
    if good:
        print(f"[nexrad_pilot] first/last fetched: "
              f"{good[0].isoformat()} .. {good[-1].isoformat()}")
    frame_bytes = fetched
    if len(good) < 2:
        print("[nexrad_pilot] insufficient frames; MRMS may be outside "
              "retention or network issue. Aborting.")
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_LOG, "a") as fp:
            fp.write(json.dumps({
                "issuance_utc": issuance.isoformat(),
                "status": "insufficient_frames",
                "n_good": len(good),
                "n_missing": len(missing),
                "n_day_keys_available": len(day_keys),
                "missing_first": missing[0].isoformat() if missing else None,
            }) + "\n")
        sys.exit(0)

    # Parse each GRIB2 into reflectivity arrays. Crop to our Indiana/Ohio
    # BBOX immediately — the full MRMS CONUS grid is ~3500×7000 (24M
    # cells) and pysteps dense Lucas-Kanade is quadratic. The pilot
    # bbox is roughly 400×900 cells (~70× less work).
    import numpy as np
    import xarray as xr
    import tempfile
    from backtest.nexrad_nowcast import BBOX
    stacks = []
    for ts in good:
        with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as fp:
            fp.write(frame_bytes[ts])
            grib_path = fp.name
        try:
            ds = xr.open_dataset(grib_path, engine="cfgrib",
                                  backend_kwargs={"indexpath": ""})
            var = next(iter(ds.data_vars))
            arr = ds[var].values
            lats = ds.latitude.values
            lons = ds.longitude.values
            # MRMS longitudes can be 0-360; normalize to -180..180
            if lons.max() > 180:
                lons = ((lons + 180) % 360) - 180
            # Crop to BBOX
            lat_mask = (lats >= BBOX["lat_min"]) & (lats <= BBOX["lat_max"])
            lon_mask = (lons >= BBOX["lon_min"]) & (lons <= BBOX["lon_max"])
            iy_idx = np.where(lat_mask)[0]
            ix_idx = np.where(lon_mask)[0]
            if iy_idx.size == 0 or ix_idx.size == 0:
                raise ValueError(f"bbox {BBOX} missed the MRMS grid")
            arr_crop = arr[iy_idx[0]:iy_idx[-1] + 1,
                            ix_idx[0]:ix_idx[-1] + 1]
            lats_crop = lats[iy_idx[0]:iy_idx[-1] + 1]
            lons_crop = lons[ix_idx[0]:ix_idx[-1] + 1]
            stacks.append((ts, arr_crop, lats_crop, lons_crop))
        except Exception as e:
            print(f"[nexrad_pilot] parse failure for {ts}: {e}")
        finally:
            try:
                Path(grib_path).unlink()
            except OSError:
                pass

    if len(stacks) < 2:
        print("[nexrad_pilot] parse failures left too few frames")
        sys.exit(0)

    # Stack into 3D (time, lat, lon). Shape should be ~(5, 400, 900).
    reflectivity = np.stack([s[1] for s in stacks])
    lats = stacks[0][2]
    lons = stacks[0][3]
    print(f"[nexrad_pilot] cropped grid: shape={reflectivity.shape}")

    # Run pysteps motion + extrapolation.
    # pysteps 1.x API: dense_lucaskanade takes numpy ndarray (T, Y, X).
    # NaN values are expected for "no echo" in Lucas-Kanade.
    try:
        from pysteps.motion.lucaskanade import dense_lucaskanade
        from pysteps.nowcasts.extrapolation import forecast
        R = reflectivity.astype("float32")
        # MRMS encodes missing/no-echo as -999 or very large negatives.
        # Treat anything below 0 dBZ as "no echo" → NaN for pysteps.
        R[~np.isfinite(R)] = np.nan
        R[R < 0] = np.nan
        motion = dense_lucaskanade(R)
        n_leads = 36  # 36 × 5 min = 180 min = 3 hours
        extrapolated = forecast(R[-1], motion, n_leads)
        print(f"[nexrad_pilot] motion+extrapolation OK: "
              f"shape={extrapolated.shape}")
    except Exception as e:
        print(f"[nexrad_pilot] pysteps failure: {e}")
        traceback.print_exc()
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_LOG, "a") as fp:
            fp.write(json.dumps({
                "issuance_utc": issuance.isoformat(),
                "status": "pysteps_failure",
                "error": str(e),
                "n_good_frames": len(good),
                "cropped_shape": list(reflectivity.shape),
            }) + "\n")
        sys.exit(0)

    # Extract station-point values at 6, 12, 24, 36 leads (30, 60, 120, 180 min)
    # Also compute the PERSISTENCE baseline: holding the current frame
    # (the most recent one in `good`) constant for each horizon. This
    # is the forecast skill bar radar extrapolation must beat.
    from backtest.nexrad_nowcast import STATION_COORDS, dbz_to_rate_mm_h
    current_frame = reflectivity[-1]   # most recent observed frame
    results = []
    # Pre-compute persistence values per station once
    persistence_per_station: dict[str, float] = {}
    for sid, (lat, lon) in STATION_COORDS.items():
        iy = int(np.argmin(np.abs(lats - lat)))
        ix = int(np.argmin(np.abs(lons - lon)))
        dbz_now = float(current_frame[iy, ix])
        persistence_per_station[sid] = dbz_now
    for horizon_min, lead_idx in [(30, 5), (60, 11), (120, 23), (180, 35)]:
        if lead_idx >= extrapolated.shape[0]:
            continue
        frame = extrapolated[lead_idx]
        for sid, (lat, lon) in STATION_COORDS.items():
            iy = int(np.argmin(np.abs(lats - lat)))
            ix = int(np.argmin(np.abs(lons - lon)))
            dbz = float(frame[iy, ix])
            persist_dbz = persistence_per_station[sid]
            # Skip only if BOTH the nowcast AND persistence are NaN —
            # a zero-reflectivity cell is a legitimate "no rain" forecast
            if np.isnan(dbz) and np.isnan(persist_dbz):
                continue
            rate = dbz_to_rate_mm_h(dbz) if not np.isnan(dbz) else 0.0
            persist_rate = (dbz_to_rate_mm_h(persist_dbz)
                              if not np.isnan(persist_dbz) else 0.0)
            # Over a horizon_min window, accumulate at this rate for
            # horizon_min/60 hours
            hours = horizon_min / 60.0
            accum_mm = rate * hours
            persist_accum_mm = persist_rate * hours
            results.append({
                "issuance_utc":        issuance.isoformat(),
                "station_id":          sid,
                "horizon_min":         horizon_min,
                "valid_end_utc":       (issuance + timedelta(minutes=horizon_min)).isoformat(),
                "nowcast_dbz":         round(dbz, 2) if not np.isnan(dbz) else None,
                "nowcast_rate_mm_h":   round(rate, 3),
                "nowcast_accum_in":    round(accum_mm * 0.0393700787, 4),
                "persist_dbz":         round(persist_dbz, 2) if not np.isnan(persist_dbz) else None,
                "persist_rate_mm_h":   round(persist_rate, 3),
                "persist_accum_in":    round(persist_accum_mm * 0.0393700787, 4),
            })

    print(f"[nexrad_pilot] produced {len(results)} station-horizon results")
    RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_LOG, "a") as fp:
        fp.write(json.dumps({
            "issuance_utc":   issuance.isoformat(),
            "status":         "ok",
            "n_input_frames": len(good),
            "n_leads":        n_leads,
            "n_results":      len(results),
        }) + "\n")
        for r in results:
            fp.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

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


def _past_mrms_frames(issuance_utc: datetime, lookback_minutes: int = 20,
                        step_min: int = 5) -> list[datetime]:
    """Return 5-minute frame timestamps strictly in the PAST relative
    to the issuance time. The newest frame is at
    (issuance - step_min), going back lookback_minutes further.

    The one-step back-off is a correctness requirement: MRMS publishes
    files at HH:MM:~30s after each nominal minute, so a frame at
    exactly HH:MM:00 (= issuance when issuance is on-the-minute) can
    only be matched by a file timestamp of HH:MM:~30s — but the strict
    actual_ts ≤ issuance filter rejects it. Backing off by 5 min ensures
    the newest desired frame is one step older than issuance; the
    corresponding MRMS file is comfortably before issuance even after
    its ~30s publication latency, so the strict eligibility filter
    accepts it.

    Returns step_min-spaced frames sorted ascending.

    Correctness: the previous implementation (pre-PR #108) spanned
    (issuance - 10min, issuance + 10min], injecting frames from the
    future we're trying to forecast — a look-ahead bias. The current
    implementation guarantees every input frame is observed strictly
    before issuance_utc and respects MRMS publication latency."""
    # Snap issuance to the nearest step_min boundary at or before it,
    # then back off ONE step so the newest desired is at
    # (snapped_boundary - step_min) ≤ issuance - step_min.
    snapped = issuance_utc.replace(
        minute=(issuance_utc.minute // step_min) * step_min,
        second=0, microsecond=0,
    )
    end = snapped - timedelta(minutes=step_min)
    frames: list[datetime] = []
    n_frames = lookback_minutes // step_min + 1
    for i in range(n_frames):
        frames.append(end - timedelta(minutes=i * step_min))
    frames.sort()   # ascending time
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
                                     max_slack_seconds: int = 300,
                                     max_actual_ts: datetime | None = None,
                                     ) -> tuple[datetime, bytes] | None:
    """Fetch and gunzip one MRMS reflectivity composite GRIB2 whose
    timestamp is closest to ts within ±max_slack_seconds. Returns
    (actual_ts, raw_grib_bytes) or None if nothing matches.

    Correctness: when max_actual_ts is provided, candidate keys whose
    ACTUAL timestamp exceeds it are rejected BEFORE the nearest-match
    search — this enforces the directive #1 requirement that no radar
    frame used by the pilot be observed after forecast issuance."""
    import boto3
    import gzip, io
    from botocore import UNSIGNED
    from botocore.config import Config
    from backtest.nexrad_nowcast import pick_nearest_key, parse_mrms_key_timestamp

    if max_actual_ts is not None:
        day_keys = [(k, t) for (k, t) in day_keys if t <= max_actual_ts]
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
    # Belt-and-braces: even if the key list was pre-filtered, refuse a
    # returned frame whose parsed timestamp exceeds the cutoff.
    if max_actual_ts is not None and actual > max_actual_ts:
        return None
    return actual, data


# Average MRMS reflectivity publication latency on noaa-mrms-pds is
# ~90 s from valid-time to availability. Allow this much slack when
# deciding what the latest frame a "real-time" forecaster could have
# consumed by issuance_utc. Historical replay respects actual_ts <=
# issuance strictly (no latency adjustment).
MRMS_PUBLICATION_LATENCY_S = 90

# Maximum observation-to-issuance lag we'll still try to nowcast
# over. Beyond this the motion field is too stale to be useful.
MAX_OBS_LAG_S = 15 * 60   # 15 minutes


def _integrate_nowcast_accum_mm(
    series: list[float],
    obs_lag_s: float,
    horizon_min: int,
    timestep_min: int,
    rate_fn,
) -> tuple[float, int, int, float | None]:
    """Integrate the extrapolated reflectivity series into
    accumulated precipitation over a prospective forecast valid
    period that starts at issuance and ends issuance + horizon_min.

    `series` is the station-point reflectivity: series[0] is the
    most recent observed frame (= frame at issuance - obs_lag_s);
    series[k] for k >= 1 is the pysteps extrapolation at
    (newest_observed + k * timestep_min).

    Because of the observation-to-issuance gap (obs_lag_s), we must
    SKIP the extrapolated leads that fall BEFORE issuance. The first
    lead whose valid time is >= issuance is:
        first_lead = ceil(obs_lag_s / (timestep_min * 60))
    (with obs_lag_s=0 or the minimum 5-min lag that our back-off
    produces, first_lead=1 exactly).

    The forecast valid period is (issuance, issuance + horizon_min].
    The LAST lead whose valid time is <= issuance + horizon_min is:
        last_lead  = first_lead + (horizon_min // timestep_min) - 1

    Each lead contributes rate × (timestep_min/60) h to accumulation.

    Returns (accum_mm, n_integrated_steps, n_valid_steps, max_dbz).
    """
    import math
    step_s = timestep_min * 60
    first_lead = max(1, math.ceil(obs_lag_s / step_s))
    n_steps = horizon_min // timestep_min
    last_lead = first_lead + n_steps - 1

    accum_mm = 0.0
    max_dbz: float | None = None
    n_valid = 0
    step_h = timestep_min / 60.0
    for s in range(first_lead, last_lead + 1):
        if s >= len(series):
            break
        dbz = series[s]
        if dbz is None:
            continue
        # NaN check without numpy: NaN != NaN
        if dbz != dbz:
            continue
        n_valid += 1
        if max_dbz is None or dbz > max_dbz:
            max_dbz = dbz
        accum_mm += rate_fn(dbz) * step_h
    return accum_mm, n_steps, n_valid, max_dbz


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

    # CORRECTNESS FIX (PR #108): target frames must be strictly in the
    # PAST relative to issuance. The previous implementation spanned
    # ±10 min around issuance, which included the future.
    target_frames = _past_mrms_frames(issuance, lookback_minutes=20)
    print(f"[nexrad_pilot] attempting {len(target_frames)} input frames "
          f"(past-only, step=5min)")

    # CORRECTNESS FIX: tolerate only ±60s per desired frame (down from
    # 180s). pysteps Lucas-Kanade's motion vectors assume a constant
    # inter-frame timestep; a ±180s slop at 5-min spacing can be a
    # 60% velocity error. ±60s caps the error at 20%.
    MAX_SLACK_S = 60

    # Directive #1 correctness: every retrieved frame must have ACTUAL
    # timestamp ≤ issuance_utc (no look-ahead via publication latency
    # or clock skew). The _fetch_reflectivity_frame_near helper now
    # enforces this constraint via max_actual_ts.
    fetched: dict[datetime, tuple[datetime, bytes]] = {}
    for desired in target_frames:
        result = _fetch_reflectivity_frame_near(
            desired, day_keys,
            max_slack_seconds=MAX_SLACK_S,
            max_actual_ts=issuance,
        )
        if result is not None:
            actual_ts, data = result
            fetched[desired] = (actual_ts, data)
    good_desired = sorted(fetched.keys())
    missing = [ts for ts in target_frames if ts not in fetched]
    print(f"[nexrad_pilot] fetched {len(good_desired)}, missing {len(missing)}")

    # Directive #2 correctness: enforce a CONSECUTIVE sequence of frames
    # ending AT issuance. Lucas-Kanade's motion vectors assume a constant
    # inter-frame timestep; a gap of 10 min between adjacent frames
    # (one missing intermediate) doubles the implied velocity. Require
    # the three most recent requested frames to be present and the
    # newest one to be within 10 min of issuance.
    MIN_CONSECUTIVE_FRAMES = 3
    # The requested target_frames are sorted ascending and step=5min.
    # The newest is target_frames[-1] (at or just before issuance).
    consecutive_tail: list[datetime] = []
    for ts in reversed(target_frames):
        if ts in fetched:
            consecutive_tail.append(ts)
        else:
            break
    consecutive_tail.reverse()
    newest_desired = target_frames[-1] if target_frames else None
    newest_actual = fetched[newest_desired][0] if newest_desired in fetched else None
    newest_lag_s = ((issuance - newest_actual).total_seconds()
                     if newest_actual else None)
    actual_intervals_s = []
    for i in range(1, len(consecutive_tail)):
        a = fetched[consecutive_tail[i - 1]][0]
        b = fetched[consecutive_tail[i]][0]
        actual_intervals_s.append(round((b - a).total_seconds(), 1))

    provenance = {
        "desired_frames":        [ts.isoformat() for ts in target_frames],
        "fetched_actual_ts":     [
            fetched[ts][0].isoformat() for ts in good_desired
        ],
        "consecutive_tail_len":  len(consecutive_tail),
        "newest_frame_lag_s":    newest_lag_s,
        "actual_intervals_s":    actual_intervals_s,
    }

    if len(consecutive_tail) < MIN_CONSECUTIVE_FRAMES:
        print(f"[nexrad_pilot] only {len(consecutive_tail)} consecutive "
              f"past frames to issuance; need {MIN_CONSECUTIVE_FRAMES}. "
              f"Aborting.")
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_LOG, "a") as fp:
            fp.write(json.dumps({
                "issuance_utc": issuance.isoformat(),
                "status": "non_consecutive_frames",
                "n_good": len(good_desired),
                "n_missing": len(missing),
                "n_consecutive_tail": len(consecutive_tail),
                "provenance": provenance,
            }) + "\n")
        sys.exit(0)

    # Keep only the consecutive tail for pysteps — using a non-adjacent
    # earlier frame alongside the consecutive pair would introduce the
    # same timestep irregularity the directive warns about.
    good_desired = consecutive_tail
    if good_desired:
        actual_offsets = [
            (fetched[ts][0] - ts).total_seconds() for ts in good_desired
        ]
        print(f"[nexrad_pilot] desired range: {good_desired[0].isoformat()} .. "
              f"{good_desired[-1].isoformat()}, offsets_s={actual_offsets}")

    # Need at least 3 consecutive past frames for a stable motion
    # estimate. The old 2-frame minimum made motion noisy.
    MIN_FRAMES = 3
    if len(good_desired) < MIN_FRAMES:
        print(f"[nexrad_pilot] insufficient frames (<{MIN_FRAMES}); "
              f"aborting.")
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_LOG, "a") as fp:
            fp.write(json.dumps({
                "issuance_utc": issuance.isoformat(),
                "status": "insufficient_frames",
                "n_good": len(good_desired),
                "n_missing": len(missing),
                "n_day_keys_available": len(day_keys),
                "missing_first": missing[0].isoformat() if missing else None,
            }) + "\n")
        sys.exit(0)

    # For downstream parse loop
    good = good_desired
    frame_bytes = {ts: fetched[ts][1] for ts in good}
    frame_actual_ts = {ts: fetched[ts][0] for ts in good}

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
        # Directive #3 correctness: distinguish MISSING data from
        # NO-ECHO. MRMS fill values are -999 or similar extreme
        # negatives; genuine no-echo returns are typically -32 to 0
        # dBZ (very light signal / clear-air). Mask only extreme
        # fill values as NaN so pysteps treats them as outside the
        # radar domain; keep near-zero negatives as valid "no rain"
        # signal that Z-R correctly maps to rate 0.
        R[~np.isfinite(R)] = np.nan
        R[R < -50] = np.nan
        motion = dense_lucaskanade(R)
        # Enough extrapolated leads to cover a 180-min horizon starting
        # at issuance, plus the worst-case observation-to-issuance lag.
        # MAX_OBS_LAG_S = 900 s = 3 extra steps at 5-min cadence.
        n_leads = 36 + 3   # 195 min total extrapolation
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

    # CORRECTNESS FIX (PR #108): accumulate by INTEGRATING the rate at
    # every 5-min timestep from lead 0 up to the horizon, instead of
    # (previously) multiplying the single final-frame rate by the full
    # horizon duration. That wrong formula amplified a 50 dBZ echo at
    # t+180min into a 3-hour-long storm that never happened.
    #
    # Each extrapolated frame = 5-min step. Rate at step s (mm/h)
    # contributes rate × (5/60) h ≈ rate × 0.0833 mm.
    #
    # Also cap reflectivity for Z-R at 53 dBZ (Fulton 1998 — above
    # that is typically hail/ground clutter, not rain). Marshall-Palmer
    # at 53 dBZ gives ~106 mm/h, a realistic max rain rate.
    from backtest.nexrad_nowcast import STATION_COORDS, dbz_to_rate_mm_h

    def _rain_rate_capped(dbz) -> float:
        """Convert dBZ → rain rate (mm/h), capping dBZ at 53 to limit
        hail contamination. Returns 0 for NaN / sub-zero / sentinel."""
        if dbz is None:
            return 0.0
        try:
            x = float(dbz)
        except (TypeError, ValueError):
            return 0.0
        if np.isnan(x):
            return 0.0
        # MRMS fill values sometimes -99 or -999; dbz_to_rate_mm_h
        # already handles ≤0 → 0.
        x_capped = min(x, 53.0)
        return dbz_to_rate_mm_h(x_capped)

    TIMESTEP_MIN = 5
    TIMESTEP_H = TIMESTEP_MIN / 60.0
    MM_TO_IN = 0.0393700787

    current_frame = reflectivity[-1]   # most recent OBSERVED frame
    persistence_per_station: dict[str, float] = {}
    for sid, (lat, lon) in STATION_COORDS.items():
        iy = int(np.argmin(np.abs(lats - lat)))
        ix = int(np.argmin(np.abs(lons - lon)))
        dbz_now = float(current_frame[iy, ix])
        persistence_per_station[sid] = dbz_now

    # Pre-extract station-point reflectivity series across every
    # extrapolation lead (plus lead 0 = current frame).
    station_series: dict[str, list[float]] = {}
    for sid, (lat, lon) in STATION_COORDS.items():
        iy = int(np.argmin(np.abs(lats - lat)))
        ix = int(np.argmin(np.abs(lons - lon)))
        # lead 0 = current observed frame; leads 1..n_leads = extrapolated.
        series = [float(current_frame[iy, ix])]
        for s in range(extrapolated.shape[0]):
            series.append(float(extrapolated[s, iy, ix]))
        station_series[sid] = series


    # Directive (correctness, latest turn): the latest OBSERVED frame
    # precedes issuance by `obs_lag_s` seconds (= publication-latency
    # back-off, typically 5 min). Extrapolated leads 1..k_offset fall
    # BEFORE issuance and must be skipped; the forecast valid period
    # is (issuance, issuance + horizon_min], NOT (newest_obs, ...].
    # This is handled in _integrate_nowcast_accum_mm via obs_lag_s.
    newest_fetched_desired = good_desired[-1]
    newest_actual = frame_actual_ts[newest_fetched_desired]
    obs_lag_s = (issuance - newest_actual).total_seconds()
    print(f"[nexrad_pilot] newest observed at {newest_actual.isoformat()}, "
          f"obs_lag={obs_lag_s:.0f}s before issuance")
    if obs_lag_s > MAX_OBS_LAG_S:
        print(f"[nexrad_pilot] obs_lag {obs_lag_s:.0f}s exceeds "
              f"MAX_OBS_LAG_S={MAX_OBS_LAG_S}s; aborting.")
        RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_LOG, "a") as fp:
            fp.write(json.dumps({
                "issuance_utc": issuance.isoformat(),
                "status": "obs_lag_exceeded",
                "obs_lag_s": obs_lag_s,
                "max_obs_lag_s": MAX_OBS_LAG_S,
                "provenance": provenance,
            }) + "\n")
        sys.exit(0)

    COMPLETENESS_MIN_PCT = 80.0

    results = []
    for horizon_min in (60, 120, 180):
        for sid in STATION_COORDS.keys():
            series = station_series[sid]
            persist_dbz = persistence_per_station[sid]
            # Integrated nowcast with step offset for obs_lag
            (nowcast_mm, n_steps, n_valid_steps, nowcast_max_dbz
              ) = _integrate_nowcast_accum_mm(
                series, obs_lag_s, horizon_min, TIMESTEP_MIN, _rain_rate_capped,
            )

            completeness_pct = round(100.0 * n_valid_steps / n_steps, 1) \
                if n_steps else 0.0
            forecast_complete = completeness_pct >= COMPLETENESS_MIN_PCT

            # Persistence: hold current-frame rate for horizon_min, no
            # extrapolation — persistence baseline uses the OBSERVED
            # rate at newest_obs and holds it unchanged.
            persist_valid = (not np.isnan(persist_dbz)) and persist_dbz > -50
            persist_rate = _rain_rate_capped(persist_dbz) if persist_valid else 0.0
            persist_mm = persist_rate * n_steps * TIMESTEP_H

            if n_valid_steps == 0 and not persist_valid:
                continue

            row = {
                "issuance_utc":          issuance.isoformat(),
                "station_id":            sid,
                "horizon_min":           horizon_min,
                "valid_start_utc":       issuance.isoformat(),
                "valid_end_utc":         (issuance + timedelta(minutes=horizon_min)).isoformat(),
                "obs_lag_s":             round(obs_lag_s, 1),
                "newest_observed_utc":   newest_actual.isoformat(),
                "n_integrated_steps":    n_steps,
                "n_valid_steps":         n_valid_steps,
                "nowcast_completeness_pct": completeness_pct,
                "forecast_complete":     forecast_complete,
                "nowcast_max_dbz":       round(nowcast_max_dbz, 2) if nowcast_max_dbz is not None else None,
                "nowcast_accum_in":      round(nowcast_mm * MM_TO_IN, 4),
                "persist_dbz":           round(persist_dbz, 2) if persist_valid else None,
                "persist_rate_mm_h":     round(persist_rate, 3),
                "persist_accum_in":      round(persist_mm * MM_TO_IN, 4),
                "persist_valid":         persist_valid,
                "pilot_algorithm":       "integrated_v4_obs_lag",
            }
            results.append(row)

    print(f"[nexrad_pilot] produced {len(results)} station-horizon results")
    RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_LOG, "a") as fp:
        fp.write(json.dumps({
            "issuance_utc":   issuance.isoformat(),
            "status":         "ok",
            "algorithm":      "integrated_v4_obs_lag",
            "n_input_frames": len(good),
            "n_leads":        n_leads,
            "n_results":      len(results),
            "provenance":     provenance,
        }) + "\n")
        for r in results:
            fp.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

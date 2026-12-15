"""
apcp_semantics.py — convert archive APCP records to local-ET daily totals,
correctly per model.

Each NOAA model encodes APCP differently in the GRIB index we fetched:

- HRRR: cumulative since model init. Values at fxx 1..48 monotonically
  increase (or stay flat). To recover hourly increments → diff.
- NBM:  per-fxx 1-hour accumulations. Values at fxx 1..48 are the
  precipitation during the hour ending at that fxx. NOT cumulative.
- GFS:  windowed 6-hour cumulative. Values at fxx 6k+1..6k+6 cumulate
  WITHIN the (6k .. 6(k+1)) window and reset at each window boundary.

This module exposes `daily_apcp_in_per_model(records, model)` which
returns {(station, init_iso): {local_date_iso: {accum_in, n_hours}}}
consistent with the HRRR-centric function in precip_harness.py.

Units: values in the archive are kg/m² (equivalent to mm). We convert
to inches at the end via MM_TO_IN.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backtest.precip_metrics import diff_cumulative

ET = ZoneInfo("America/Indiana/Indianapolis")
MM_PER_KG_M2 = 1.0
MM_TO_IN = 0.0393700787


def _bucket_hourly_to_days(
    station: str,
    init_iso: str,
    hourly_mm_by_fxx: dict[int, float | None],
) -> dict[tuple, dict[str, dict]]:
    """
    Given {fxx: mm_in_that_hour}, bucket into local-ET days.
    Returns {(station, init_iso): {date_iso: {accum_in, n_hours}}}.
    """
    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"accum_in": 0.0, "n_hours": 0}))
    init_dt = datetime.fromisoformat(init_iso)
    for fxx, mm in hourly_mm_by_fxx.items():
        if mm is None:
            continue
        valid_utc = init_dt + timedelta(hours=fxx)
        local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        bucket = out[(station, init_iso)][local_day]
        bucket["accum_in"] += mm * MM_TO_IN
        bucket["n_hours"]  += 1
    return out


def _hrrr_hourly(fxx_values: dict[int, float]) -> dict[int, float | None]:
    """HRRR: cumulative → diff."""
    return diff_cumulative(fxx_values)


def _nbm_hourly(fxx_values: dict[int, float]) -> dict[int, float | None]:
    """NBM: already per-hour accumulations."""
    return {fxx: max(0.0, v) for fxx, v in fxx_values.items()}


def _gefs_mean_hourly(fxx_values: dict[int, float]) -> dict[int, float | None]:
    """
    GEFS mean APCP accumulation structure (from inspection of
    `0-3 hour acc fcst` / `0-6 hour acc fcst` / `6-9 hour acc fcst`
    labels in the idx):

    - fxx 3  → window [0, 3]
    - fxx 6  → window [0, 6]   (cumulative over first 6h window)
    - fxx 9  → window [6, 9]
    - fxx 12 → window [6, 12]  (cumulative over second 6h window)
    - fxx 15 → window [12, 15]
    - fxx 18 → window [12, 18] ...

    Pattern: for fxx % 6 == 0 the value is a 6-hour window total;
    for fxx % 6 == 3 the value is a 3-hour sub-window that overlaps
    with the next 6-hour total — so the 6-hour totals are already
    sufficient to sum the full day.

    Simplest correct decode: take only fxx values at multiples of 6.
    Each represents a 6-hour accumulation window END. The hours
    covered by the fxx-6 value are (fxx-6, fxx]. Attribute all the
    accumulation to the midpoint fxx-3 (or equivalently distribute
    equally across the 6 hours). We keep it simple here and attribute
    1/6 of the window total to EACH hour (fxx-5, fxx-4, ..., fxx).
    """
    if not fxx_values:
        return {}
    hourly: dict[int, float | None] = {}
    for fxx, v in fxx_values.items():
        if fxx % 6 != 0:
            continue  # Skip 3-hour sub-windows
        if v is None:
            continue
        per_hour = max(0.0, v) / 6.0
        for h in range(fxx - 5, fxx + 1):
            hourly[h] = per_hour
    return hourly


def _gfs_hourly(fxx_values: dict[int, float]) -> dict[int, float | None]:
    """
    GFS: windowed 6-hour cumulative. Values cumulate WITHIN (6k .. 6(k+1)).

    Within window [w_start, w_end=w_start+6], value at fxx = cumulative
    precip from w_start up through end of hour fxx. To recover the hour
    (fxx-1 → fxx) contribution, diff within each window.
    """
    if not fxx_values:
        return {}
    by_window: dict[int, dict[int, float]] = defaultdict(dict)
    for fxx, v in fxx_values.items():
        window_start = ((fxx - 1) // 6) * 6  # fxx 1-6 → window 0; fxx 7-12 → window 6
        by_window[window_start][fxx] = v
    hourly: dict[int, float | None] = {}
    for w_start, window_fxx in by_window.items():
        # Pretend window starts at 0 cumulative, then diff within.
        # window_fxx.keys() are the fxx values within this window.
        # They should be w_start+1 .. w_start+6, but may be missing.
        sorted_fxx = sorted(window_fxx.keys())
        prev_cum = 0.0  # Window resets to 0 at boundary
        for fxx in sorted_fxx:
            v = window_fxx[fxx]
            delta = max(0.0, v - prev_cum)
            hourly[fxx] = delta
            prev_cum = v
    return hourly


def daily_apcp_in_per_model(
    records: list[dict], model: str,
) -> dict[tuple, dict[str, dict]]:
    """
    Model-aware daily APCP aggregation.

    records: archive rows for ONE model (variable == "APCP_srf").
    model:   "hrrr" | "nbm" | "gfs"

    Returns {(station, init_iso): {local_date_iso: {accum_in, n_hours}}}.
    """
    semantics = {
        "hrrr": _hrrr_hourly,
        "nbm":  _nbm_hourly,
        "gfs":  _gfs_hourly,
        "gefs_mean": _gefs_mean_hourly,
    }
    if model not in semantics:
        raise ValueError(f"unknown model: {model!r}")

    by_init = defaultdict(dict)
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"accum_in": 0.0, "n_hours": 0}))
    for (station, init_iso), fxx_cum in by_init.items():
        hourly_mm = semantics[model](fxx_cum)
        day_buckets = _bucket_hourly_to_days(station, init_iso, hourly_mm)
        for key, by_day in day_buckets.items():
            for day, bucket in by_day.items():
                out[key][day]["accum_in"] += bucket["accum_in"]
                out[key][day]["n_hours"]  += bucket["n_hours"]
    return out

"""
precip_event_driver.py — run event detection + matching on HRRR
hourly forecasts vs IEM hourly MRMS observations, produce
timing-error summaries per station.

The hourly MRMS acquisition runs via `backtest.observations
--hourly`, writing one JSONL line per (station, date) with an
embedded `hourly` list of {hour_utc, precip_in} dicts. HRRR hourly
comes from the archive's APCP_srf records, through `diff_cumulative`.

For each (station, init), aggregate:
  - 24 hourly forecast accumulations (indexed by UTC hour of day)
  - 24 hourly observed accumulations (same indexing)

Detect events in both, match within ±6 hours, summarise.

Writes backtest/precip_event_summary.json. Prints a short per-station
report.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from backtest.precip_events import detect_events, match_events, summarise_matches
from backtest.precip_metrics import diff_cumulative
from backtest.archive_loader import load_archive

ROOT = Path(__file__).resolve().parent.parent
OBS_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "hourly"
SUMMARY_PATH   = ROOT / "backtest" / "precip_event_summary.json"


def load_hourly_mrms() -> dict[str, dict[str, list[float]]]:
    """
    Return {station_id: {date: [24 hourly precip_in, None filled]}}
    """
    out: dict[str, dict[str, list[float]]] = defaultdict(dict)
    if not OBS_HOURLY_DIR.exists():
        return out
    for p in sorted(OBS_HOURLY_DIR.glob("*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = r.get("station_id")
            d   = r.get("date")
            if not sid or not d:
                continue
            series = [None] * 24
            for h in r.get("hourly", []):
                hour = h.get("hour_utc")
                v    = h.get("precip_in")
                if isinstance(hour, int) and 0 <= hour < 24 and v is not None:
                    series[hour] = float(v)
            out[sid][d] = series
    return out


def forecast_hourly_by_date(records: list[dict]) -> dict:
    """
    Transform APCP_srf records into
      {station: {date_utc: {hour_utc: increment_in}}}

    HRRR APCP is cumulative since init; we diff consecutive fxx values
    to get hourly increments (kg/m² ≈ mm → inches).
    """
    MM_TO_IN = 0.0393700787
    by_init: dict[tuple, dict[int, float]] = defaultdict(dict)
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[str, dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict))
    for (station, init_iso), cum in by_init.items():
        hourly = diff_cumulative(cum)
        init_dt = datetime.fromisoformat(init_iso)
        for fxx, val in hourly.items():
            if val is None:
                continue
            valid_utc = init_dt + timedelta(hours=fxx)
            date_utc  = valid_utc.strftime("%Y-%m-%d")
            hour_utc  = valid_utc.hour
            # Convert kg/m² to inches; a single fxx produces one hour.
            out[station][date_utc][hour_utc] = val * MM_TO_IN
    return out


def run(threshold: float = 0.01, max_offset_hours: int = 6):
    archive = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    f_hourly = forecast_hourly_by_date(archive)
    o_hourly = load_hourly_mrms()

    all_matches_by_station: dict[str, list[dict]] = defaultdict(list)
    per_day_rows: list[dict] = []
    for station, days in f_hourly.items():
        obs_days = o_hourly.get(station, {})
        for date_str, fx_hours in sorted(days.items()):
            # Only run on days where we have a full observed series
            # (avoid the "missing observed ≡ dry" fallacy).
            obs_series = obs_days.get(date_str)
            if obs_series is None:
                continue
            # Only use days where we have forecast coverage ≥ some fraction
            if sum(1 for v in obs_series if v is not None) < 20:
                continue
            fcst_series = [fx_hours.get(h) for h in range(24)]
            if sum(1 for v in fcst_series if v is not None) < 20:
                continue
            fcst_events = detect_events(fcst_series, threshold=threshold)
            obs_events  = detect_events(obs_series,  threshold=threshold)
            m = match_events(fcst_events, obs_events, max_offset_hours=max_offset_hours)
            all_matches_by_station[station].append(m)
            per_day_rows.append({
                "station":           station,
                "date":              date_str,
                "n_forecast_events": len(fcst_events),
                "n_observed_events": len(obs_events),
                "n_matched":         len(m["matched"]),
                "n_false_alarms":    len(m["false_alarms"]),
                "n_missed":          len(m["missed_events"]),
            })

    summary = {}
    for station, matches in all_matches_by_station.items():
        summary[station] = summarise_matches(matches)

    out = {
        "n_station_days": len(per_day_rows),
        "stations":       sorted(summary.keys()),
        "per_station":    summary,
        "per_day":        per_day_rows[:200],   # cap for readability
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    print(f"\n=== HRRR hourly event verification vs hourly MRMS ===\n")
    if not summary:
        print("No matched (station, date) pairs — hourly observations and/or "
              "hourly forecast coverage not yet in place.")
        return
    print(f"{'Station':<6} {'Matched':>7} {'Missed':>7} {'FA':>5} "
          f"{'POD':>6} {'FAR':>6} {'CSI':>6} "
          f"{'|Onset|':>8} {'OnsetBias':>10} {'|Dur|':>7} {'|Total|':>8} "
          f"{'|PeakHr|':>9} {'PeakHrBias':>11} {'|PeakInt|':>10}")
    print("-" * 130)
    def _f(x, fmt): return (fmt % x) if x is not None else "    —   "
    for station, s in sorted(summary.items()):
        print(f"{station:<6} {s['n_matched']:>7} {s['n_missed']:>7} {s['n_false_alarms']:>5} "
              f"{_f(s['pod_events'],'%6.3f'):>6} {_f(s['far_events'],'%6.3f'):>6} "
              f"{_f(s['csi_events'],'%6.3f'):>6} "
              f"{_f(s['mean_abs_onset_err_hr'],'%8.2f'):>8} "
              f"{_f(s['mean_signed_onset_err_hr'],'%+10.2f'):>10} "
              f"{_f(s['mean_abs_duration_err_hr'],'%7.2f'):>7} "
              f"{_f(s['mean_abs_total_err_in'],'%8.3f'):>8} "
              f"{_f(s.get('mean_abs_peak_hour_err_hr'),'%9.2f'):>9} "
              f"{_f(s.get('mean_signed_peak_hour_err_hr'),'%+11.2f'):>11} "
              f"{_f(s.get('mean_abs_peak_err_in_per_hr'),'%10.3f'):>10}")


if __name__ == "__main__":
    run()

"""
precip_event_driver_iem.py — rerun HRRR event-level timing
verification using IEM ASOS gauge hourly as ground truth, replacing
the ERA5-based ground truth from the original precip_event_driver.

Context: PR #76-ish comparison showed Open-Meteo ERA5 reports ~50%
more wet hours than IEM gauges on the same UTC hours. Event counts
and timing metrics computed against Open-Meteo were systematically
inflated. This driver recomputes everything against IEM.

Writes backtest/precip_event_summary_iem.json so the ERA5-based
precip_event_summary.json remains for comparison.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from backtest.archive_loader import load_archive
from backtest.iem_vs_openmeteo import _load_iem_hourly
from backtest.precip_events import detect_events, match_events, summarise_matches
from backtest.precip_metrics import diff_cumulative

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "precip_event_summary_iem.json"
MM_TO_IN = 0.0393700787


def _load_iem_as_daily_series(stations: list[str]) -> dict[str, dict[str, list[float | None]]]:
    """
    Convert IEM ASOS hourly JSONL (one record per UTC hour) into
    {station: {date_str: [24 hourly precip_in, None filled]}} for
    use by the event detector.
    """
    out: dict[str, dict[str, list[float | None]]] = defaultdict(
        lambda: defaultdict(lambda: [None] * 24))
    for station in stations:
        iem = _load_iem_hourly(station)
        for hour_iso, p in iem.items():
            dt = datetime.fromisoformat(hour_iso)
            day = dt.strftime("%Y-%m-%d")
            out[station][day][dt.hour] = p
    return {k: dict(v) for k, v in out.items()}


def _forecast_hourly_by_date(archive: list[dict]) -> dict[str, dict[str, dict[int, float]]]:
    """Mirror of precip_event_driver.forecast_hourly_by_date."""
    by_init = defaultdict(dict)
    for r in archive:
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
            out[station][date_utc][hour_utc] = val * MM_TO_IN
    return out


def run(threshold: float = 0.01, max_offset_hours: int = 6):
    archive = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    f_hourly = _forecast_hourly_by_date(archive)

    # IEM-only stations (FTCY has no ASOS)
    iem_stations = ["IND", "CMH", "DAY", "SPI"]
    iem_hourly = _load_iem_as_daily_series(iem_stations)

    all_matches_by_station: dict[str, list[dict]] = defaultdict(list)
    per_day_rows: list[dict] = []
    for station in iem_stations:
        obs_days = iem_hourly.get(station, {})
        fx_days  = f_hourly.get(station, {})
        for date_str in sorted(fx_days.keys() & obs_days.keys()):
            obs_series = obs_days[date_str]
            if sum(1 for v in obs_series if v is not None) < 20:
                continue
            fcst_series = [fx_days[date_str].get(h) for h in range(24)]
            if sum(1 for v in fcst_series if v is not None) < 20:
                continue
            fcst_events = detect_events(fcst_series, threshold=threshold)
            obs_events  = detect_events(obs_series, threshold=threshold)
            m = match_events(fcst_events, obs_events, max_offset_hours=max_offset_hours)
            all_matches_by_station[station].append(m)
            per_day_rows.append({
                "station":         station,
                "date":            date_str,
                "n_forecast_events": len(fcst_events),
                "n_observed_events": len(obs_events),
                "n_matched":       len(m["matched"]),
                "n_false_alarms":  len(m["false_alarms"]),
                "n_missed":        len(m["missed_events"]),
            })

    summary = {}
    for station, matches in all_matches_by_station.items():
        summary[station] = summarise_matches(matches)

    out = {
        "ground_truth":    "iem_asos_p01i",
        "n_station_days":  len(per_day_rows),
        "per_station":     summary,
        "per_day":         per_day_rows[:200],
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    print(f"\n=== HRRR event verification vs IEM ASOS gauge ground truth ===\n")
    print(f"(replaces PR #39 Open-Meteo ERA5 ground truth)\n")
    if not summary:
        print("No matched days — IEM data not yet available.")
        return

    print(f"{'Station':<8} {'Match':>5} {'Miss':>4} {'FA':>3} "
          f"{'POD':>5} {'FAR':>5} {'CSI':>5} "
          f"{'|Onset|':>8} {'OnsetBias':>10} {'|Dur|':>7} {'|Total|':>8}")
    print("-" * 85)
    def _f(x, fmt): return (fmt % x) if x is not None else f"{'n/a':>5}"
    for st, s in sorted(summary.items()):
        print(f"{st:<8} {s['n_matched']:>5} {s['n_missed']:>4} "
              f"{s['n_false_alarms']:>3} "
              f"{_f(s['pod_events'], '%5.3f'):>5} "
              f"{_f(s['far_events'], '%5.3f'):>5} "
              f"{_f(s['csi_events'], '%5.3f'):>5} "
              f"{_f(s['mean_abs_onset_err_hr'], '%8.2f'):>8} "
              f"{_f(s['mean_signed_onset_err_hr'], '%+10.2f'):>10} "
              f"{_f(s['mean_abs_duration_err_hr'], '%7.2f'):>7} "
              f"{_f(s['mean_abs_total_err_in'], '%8.3f'):>8}")


if __name__ == "__main__":
    run()

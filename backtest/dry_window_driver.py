"""
dry_window_driver.py — apply dry-window verification to HRRR forecasts
vs hourly MRMS observations at the 5 replica stations.

Reports per-station:
  - n_days with both forecast & obs
  - total forecast dry windows (duration >= min_window_h)
  - POD / FAR / CSI at window level
  - mean duration error (hours)

This is a direct answer to the directive's "whether predicted dry
weather windows materialize" priority.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.dry_windows import (
    detect_dry_windows, match_dry_windows, pod, far, csi,
)
from backtest.precip_event_driver import load_hourly_mrms
from backtest.precip_metrics import diff_cumulative, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "dry_window_summary.json"
ROWS_LOG     = ROOT / "backtest" / "dry_window_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MM_TO_IN = 0.0393700787
MIN_WINDOW_H = 4  # 4+ hour dry windows
OVERLAP_FRAC = 0.5


def _hrrr_hourly_by_station_date(archive: list[dict]) -> dict[tuple, list[float | None]]:
    by_init = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, list[float | None]] = {}
    for (station, init_iso), fxx_vals in by_init.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        hourly_mm = diff_cumulative(fxx_vals)
        buf = [None] * 24
        for fxx, mm in hourly_mm.items():
            if mm is None:
                continue
            hour_idx = (init_dt.hour + fxx - 1) % 24
            if hour_idx >= 24:
                continue
            buf[hour_idx] = max(0.0, mm) * MM_TO_IN
        out[(station, init_local)] = buf
    return out


def run():
    archive = load_archive("hrrr")
    forecasts = _hrrr_hourly_by_station_date(archive)
    obs = load_hourly_mrms()

    all_rows: list[dict] = []
    per_station: dict = {}

    for station in sorted(obs.keys()):
        hits = 0
        fa = 0
        miss = 0
        dur_errs = []
        day_count = 0
        for date, f_hourly in sorted(forecasts.items()):
            if date[0] != station:
                continue
            o_hourly = obs[station].get(date[1])
            if o_hourly is None:
                continue
            day_count += 1
            f_dry = detect_dry_windows(f_hourly, threshold=THRESHOLD_TRACE)
            o_dry = detect_dry_windows(o_hourly, threshold=THRESHOLD_TRACE)
            res = match_dry_windows(f_dry, o_dry,
                                     min_window_h=MIN_WINDOW_H,
                                     overlap_frac=OVERLAP_FRAC)
            hits += res["hits"]
            fa   += res["false_alarms"]
            miss += res["misses"]
            dur_errs.extend(abs(m["duration_error_h"]) for m in res["matched"])
            all_rows.append({
                "station": station, "target_date": date[1],
                "f_dry_windows":   len([w for w in f_dry if w["duration_h"] >= MIN_WINDOW_H]),
                "o_dry_windows":   len([w for w in o_dry if w["duration_h"] >= MIN_WINDOW_H]),
                "hits":            res["hits"],
                "false_alarms":    res["false_alarms"],
                "misses":          res["misses"],
            })

        per_station[station] = {
            "n_days":       day_count,
            "hits":         hits,
            "false_alarms": fa,
            "misses":       miss,
            "pod":          round(pod(hits, miss), 3),
            "far":          round(far(hits, fa), 3),
            "csi":          round(csi(hits, miss, fa), 3),
            "mean_abs_duration_error_h":
                round(mean(dur_errs), 2) if dur_errs else None,
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "min_window_h":  MIN_WINDOW_H,
        "overlap_frac":  OVERLAP_FRAC,
        "stations":      sorted(per_station.keys()),
        "per_station":   per_station,
    }, indent=2))

    print(f"\n=== Dry-window verification (>= {MIN_WINDOW_H}h) ===\n")
    print(f"{'Station':<8} {'Days':>4} {'Hits':>4} {'FA':>4} {'Miss':>4} "
          f"{'POD':>6} {'FAR':>6} {'CSI':>6} {'|Dur err|':>10}")
    print("-" * 70)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        dur = r["mean_abs_duration_error_h"]
        dur_s = f"{dur:>10.2f}" if dur is not None else f"{'n/a':>10}"
        print(f"{st:<8} {r['n_days']:>4} {r['hits']:>4} {r['false_alarms']:>4} "
              f"{r['misses']:>4} {r['pod']:>6.2f} {r['far']:>6.2f} "
              f"{r['csi']:>6.2f} {dur_s}")


if __name__ == "__main__":
    run()

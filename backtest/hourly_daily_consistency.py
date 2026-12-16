"""
hourly_daily_consistency.py — verify that sum-of-hourly-observed
precipitation matches daily observed totals at each (station, date).

The hourly observations come from Open-Meteo archive (ERA5-based);
the daily observations come from IEM ASOS (gauge) + MRMS fallback
(radar). If these two sources disagree systematically, one is
wrong.

Procedure:
  For each (station, date) with both hourly and daily data:
  1. Compute sum of hourly precip_in.
  2. Compare to daily precip_in.
  3. Flag discrepancies > 0.10 inches as "disagreement."

Reports per-station:
  - n_days matched
  - median |sum_hourly - daily|
  - max discrepancy
  - directional bias (sum_hourly - daily)

This is directive priority #3: independent hourly precipitation
verification. If the two independent sources agree, we can treat
Open-Meteo hourly as a trustworthy ground truth. If they disagree,
we need to resolve which to trust.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from backtest.archive_loader import load_observations

ROOT = Path(__file__).resolve().parent.parent
HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "hourly"
SUMMARY_PATH = ROOT / "backtest" / "hourly_daily_consistency.json"


def run():
    daily_obs = load_observations()
    # daily_obs[station][date]["precip_in"]

    per_station = {}
    for f in sorted(HOURLY_DIR.glob("*.jsonl")):
        station = f.stem
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        diffs = []
        gauge_only = []  # daily reported wet but hourly reported dry
        hourly_only = []  # hourly reported wet but daily dry
        for r in rows:
            date = r["date"]
            hourly = r.get("hourly") or []
            if len(hourly) < 20:
                continue
            sum_hourly = sum((h.get("precip_in") or 0.0) for h in hourly)
            d_rec = daily_obs.get(station, {}).get(date)
            if d_rec is None or d_rec.get("precip_in") is None:
                continue
            daily = d_rec["precip_in"]
            diff = sum_hourly - daily
            diffs.append({
                "date": date,
                "sum_hourly": round(sum_hourly, 3),
                "daily":      round(daily, 3),
                "diff":       round(diff, 3),
            })
            if daily > 0.01 and sum_hourly <= 0.01:
                gauge_only.append({"date": date, "daily": round(daily, 3)})
            if sum_hourly > 0.01 and daily <= 0.01:
                hourly_only.append({"date": date, "sum_hourly": round(sum_hourly, 3)})
        n = len(diffs)
        if n == 0:
            continue
        abs_diffs = [abs(d["diff"]) for d in diffs]
        signed_diffs = [d["diff"] for d in diffs]
        big_discrepancies = [d for d in diffs if abs(d["diff"]) > 0.10]
        per_station[station] = {
            "n_matched_days":        n,
            "median_abs_diff":       round(median(abs_diffs), 3),
            "max_abs_diff":          round(max(abs_diffs), 3),
            "mean_signed_diff":      round(sum(signed_diffs) / n, 3),
            "big_discrepancy_count": len(big_discrepancies),
            "big_discrepancy_frac":  round(len(big_discrepancies) / n, 3),
            "gauge_only_count":      len(gauge_only),
            "hourly_only_count":     len(hourly_only),
            "worst_discrepancies":   sorted(diffs, key=lambda d: -abs(d["diff"]))[:5],
        }

    SUMMARY_PATH.write_text(json.dumps({
        "stations":    sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Hourly (Open-Meteo) vs Daily (ASOS/MRMS) consistency ===\n")
    print(f"{'Station':<8} {'N':>4} {'|med|':>7} {'|max|':>7} "
          f"{'bias':>7} {'>.10':>5} {'g-only':>7} {'h-only':>7}")
    print("-" * 70)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n_matched_days']:>4} "
              f"{r['median_abs_diff']:>7.3f} {r['max_abs_diff']:>7.3f} "
              f"{r['mean_signed_diff']:>+7.3f} "
              f"{r['big_discrepancy_count']:>5} "
              f"{r['gauge_only_count']:>7} {r['hourly_only_count']:>7}")

    print("\nColumn key:")
    print("  |med|   : median |sum_hourly - daily|")
    print("  |max|   : max    |sum_hourly - daily|")
    print("  bias    : mean(sum_hourly - daily)  (+ = hourly over-reports)")
    print("  >.10    : # days where discrepancy > 0.10 in")
    print("  g-only  : daily reports wet, hourly reports zero (ASOS/MRMS saw it, OM missed)")
    print("  h-only  : hourly reports wet, daily reports zero (OM saw it, ASOS/MRMS missed)")


if __name__ == "__main__":
    run()

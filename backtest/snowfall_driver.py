"""
snowfall_driver.py — apply the snowfall module to the HRRR archive and
report daily snowfall at lead 0 for the Oct-Dec 2026 period.

Observations: we have daily liquid-equivalent (MRMS / Open-Meteo) but
NOT daily measured snowfall. So this driver can only report:
  - Days flagged as snow-potential (snow_fraction > 0 or mixed_fraction > 0)
  - Predicted snowfall amount per day
  - Observed liquid precipitation on those same days (for sanity-check)

This is the baseline infrastructure. Independent SNOWFALL verification
requires either:
  - CoCoRaHS daily snowfall observations (free, networked)
  - IEM daily COOP snow reports
  - NOHRSC gridded snowfall analysis

Those are in the follow-up plan. For now we confirm the module runs on
real archive data and produces reasonable-looking forecasts.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.snowfall import daily_snowfall_in
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "snowfall_summary.json"
ROWS_LOG     = ROOT / "backtest" / "snowfall_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


def run():
    archive = load_archive("hrrr")
    daily = daily_snowfall_in(archive)
    obs = load_observations()

    rows: list[dict] = []
    per_station: dict = {}

    for (station, init_iso), by_day in daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        rows.append({
            "station":        station,
            "target_date":    init_local,
            "snow_in":        bucket["snow_in"],
            "liquid_in":      bucket["liquid_in"],
            "rain_fraction":  bucket["rain_fraction"],
            "snow_fraction":  bucket["snow_fraction"],
            "mixed_fraction": bucket["mixed_fraction"],
            "observed_liquid_in": obs.get(station, {}).get(init_local, {}).get("precip_in"),
        })

    # Per-station summary
    by_station = defaultdict(list)
    for r in rows:
        by_station[r["station"]].append(r)
    for st, rr in by_station.items():
        snow_days = [r for r in rr if r["snow_in"] > 0]
        all_snow  = sum(r["snow_in"] for r in rr)
        per_station[st] = {
            "n": len(rr),
            "total_liquid_in":       round(sum(r["liquid_in"] for r in rr), 2),
            "total_forecast_snow_in": round(all_snow, 2),
            "days_with_snow_forecast": len(snow_days),
            "max_daily_snow_in":     round(max((r["snow_in"] for r in rr), default=0), 2),
            "rain_days":  sum(1 for r in rr if r["rain_fraction"]  > 0.5),
            "snow_days":  sum(1 for r in rr if r["snow_fraction"]  > 0.5),
            "mixed_days": sum(1 for r in rr if r["mixed_fraction"] > 0.5
                              and r["rain_fraction"] <= 0.5 and r["snow_fraction"] <= 0.5),
        }

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
        "scope": "2026-10-01 → 2026-12-13, HRRR lead-0 only",
    }, indent=2))

    print("\n=== Snowfall baseline from HRRR archive (Oct-Dec 2026) ===\n")
    print(f"{'Station':<8} {'N':>4} {'TotLiq':>8} {'TotSnow':>8} "
          f"{'SnowDays':>9} {'MaxDailySnow':>14}  Type breakdown")
    print("-" * 90)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        tb = f"rain={r['rain_days']}  snow={r['snow_days']}  mixed={r['mixed_days']}"
        print(f"{st:<8} {r['n']:>4} {r['total_liquid_in']:>8.2f} "
              f"{r['total_forecast_snow_in']:>8.2f} "
              f"{r['days_with_snow_forecast']:>9}  "
              f"{r['max_daily_snow_in']:>14.2f}  {tb}")

    # Show any days with snow forecast > 1" as spot check
    big_snow = sorted([r for r in rows if r["snow_in"] > 1.0],
                      key=lambda r: r["snow_in"], reverse=True)[:5]
    if big_snow:
        print("\nTop forecast-snow days (snow_in > 1\"):")
        print(f"{'Station':<8} {'Date':<12} {'Snow':>6}  {'Liq':>5}  Obs_liq  Snow%  Mixed%")
        for b in big_snow:
            ol = b["observed_liquid_in"]
            ol_s = f"{ol:>5}" if ol is not None else "  n/a"
            print(f"{b['station']:<8} {b['target_date']:<12} "
                  f"{b['snow_in']:>6.2f}  {b['liquid_in']:>5.3f}  {ol_s}   "
                  f"{int(b['snow_fraction']*100):>3}%    {int(b['mixed_fraction']*100):>3}%")


if __name__ == "__main__":
    run()

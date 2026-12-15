"""
storm_type_driver.py — apply the storm-type classifier to the HRRR archive
and compare precipitation MAE across regimes.

HYPOTHESIS to test: HRRR's precipitation MAE varies systematically by
storm regime. Rare, intense convective days should have the largest MAE;
widespread stratiform days the smallest.

Procedure:
  1. Classify each (station, lead-0 target_date) using HRRR forecast-
     time atmospheric stats.
  2. Join with observed precipitation and HRRR forecast precipitation.
  3. Report MAE and count per regime, per station, and pooled.

If regimes show meaningfully different MAE, we have motivation for
regime-specific calibration. If they don't, the regime labels add no
value beyond the already-tested PWAT/CAPE continuous predictors.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import daily_apcp_in, MIN_COVERAGE_HOURS
from backtest.storm_type import _hrrr_daily_atmo_stats

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "storm_type_summary.json"
ROWS_LOG     = ROOT / "backtest" / "storm_type_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


def run():
    archive = load_archive("hrrr")
    stats = _hrrr_daily_atmo_stats(archive)
    daily = daily_apcp_in([r for r in archive if r.get("variable") == "APCP_srf"])
    obs = load_observations()

    rows: list[dict] = []
    for (station, init_iso), by_day in daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        s_rec = stats.get((station, init_iso), {}).get(init_local)
        if not s_rec:
            continue
        o_rec = obs.get(station, {}).get(init_local)
        if not o_rec or o_rec.get("precip_in") is None:
            continue
        forecast_in = bucket["accum_in"]
        observed_in = o_rec["precip_in"]
        rows.append({
            "station":     station,
            "target_date": init_local,
            "regime":      s_rec["regime"],
            "cape_max":    round(s_rec["cape_max"], 1),
            "pwat_max_mm": round(s_rec["pwat_max_mm"], 2),
            "wind_max":    round(s_rec["wind_max"], 2),
            "temp_mean_f": round(s_rec["temp_mean_f"], 1),
            "forecast_in": round(forecast_in, 3),
            "observed_in": observed_in,
            "abs_error":   round(abs(forecast_in - observed_in), 4),
        })

    # Per-station per-regime summary
    per_station_regime = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_station_regime[r["station"]][r["regime"]].append(r["abs_error"])

    summary = {}
    for station in sorted(per_station_regime.keys()):
        summary[station] = {}
        for regime, errs in per_station_regime[station].items():
            summary[station][regime] = {
                "n":   len(errs),
                "mae": round(mean(errs), 4),
                "max_abs_error": round(max(errs), 3),
            }

    # Pooled by regime
    pooled = defaultdict(list)
    for r in rows:
        pooled[r["regime"]].append(r["abs_error"])
    pooled_summary = {
        regime: {
            "n":   len(errs),
            "mae": round(mean(errs), 4),
        }
        for regime, errs in pooled.items()
    }

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "per_station_regime": summary,
        "pooled_regime":      pooled_summary,
    }, indent=2))

    print("\n=== HRRR precip MAE by storm regime (lead 0) ===\n")
    print("Pooled across stations:")
    print(f"{'Regime':<15} {'N':>4} {'MAE':>7}")
    for regime, stat in sorted(pooled_summary.items(),
                                  key=lambda kv: -kv[1]["mae"]):
        print(f"{regime:<15} {stat['n']:>4} {stat['mae']:>7.4f}")

    print("\nPer-station breakdown:")
    print(f"{'Station':<8} {'Regime':<15} {'N':>4} {'MAE':>7}")
    print("-" * 44)
    for st in sorted(summary.keys()):
        for regime, stat in sorted(summary[st].items(),
                                     key=lambda kv: -kv[1]["mae"]):
            print(f"{st:<8} {regime:<15} {stat['n']:>4} {stat['mae']:>7.4f}")
        print()


if __name__ == "__main__":
    run()

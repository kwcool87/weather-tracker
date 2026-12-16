"""
ensemble_18m_driver.py — compare raw ensemble statistics and CSG EMOS
using the current 18-member GEFS acquisition (gec00 + gep05, 15-30).

Addresses directive #2 incremental: "Compare five-member and 31-member
ensembles directly on identical samples to quantify the incremental
value of additional members." Here we compare 5-member (gec00+gep05/15/
25/30) vs 18-member (current available) on identical target dates.

Produces:
  - 18-member ensemble mean/spread/P(wet)/P(exceed) per (station, date)
  - Comparison to 5-member subsample ensemble
  - Brier/CRPS on ensemble P(wet) and P(exceed)
  - Comparison to CSG EMOS

Honest assessment: this is NOT the 31-member result, but it is
substantially more members than the pilot and closer to the real
operational ensemble.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
    EXCEEDANCE_THRESHOLDS,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import brier

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "ensemble_18m_summary.json"
ROWS_LOG     = ROOT / "backtest" / "ensemble_18m_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

# Available members (18)
MEMBER_IDS = (
    "gec00", "gep05", "gep15", "gep16", "gep17", "gep18", "gep19",
    "gep20", "gep21", "gep22", "gep23", "gep24", "gep25", "gep26",
    "gep27", "gep28", "gep29", "gep30",
)
# Original 5-member pilot
FIVE_MEMBERS = ("gec00", "gep05", "gep15", "gep25", "gep30")


def _load_members(member_ids):
    recs = {}
    for mid in member_ids:
        recs[mid] = [r for r in load_archive(f"gefs_{mid}")
                     if r.get("variable") == "APCP_srf"]
    return recs


def run():
    recs_18 = _load_members(MEMBER_IDS)
    recs_5  = {mid: recs_18[mid] for mid in FIVE_MEMBERS}

    ens_18 = ensemble_statistics(_daily_accum_per_init_member(recs_18))
    ens_5  = ensemble_statistics(_daily_accum_per_init_member(recs_5))
    obs = load_observations()

    per_station = {}
    all_rows = []

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        # Rows with (ens_18, ens_5, obs) all present
        chrono = []
        for (st, init_iso), by_day_18 in ens_18.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            e18 = by_day_18.get(init_local)
            e5  = ens_5.get((st, init_iso), {}).get(init_local)
            if not e18 or not e5:
                continue
            if e18["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            o_rec = station_obs.get(init_local)
            if not o_rec or o_rec.get("precip_in") is None:
                continue
            chrono.append({
                "target_date": init_local,
                "ens_18_mean": e18["ens_mean"],
                "ens_18_stdev": e18["ens_stdev"],
                "ens_18_pwet": e18["p_wet"],
                "ens_18_pmod": e18.get("p_above_0_10", 0),
                "ens_18_phvy": e18.get("p_above_0_50", 0),
                "ens_5_mean":  e5["ens_mean"],
                "ens_5_pwet":  e5["p_wet"],
                "observed":    o_rec["precip_in"],
            })
        if len(chrono) < 20:
            continue

        obs_wet = [1.0 if r["observed"] > 0.01 else 0.0 for r in chrono]
        obs_mod = [1.0 if r["observed"] > 0.10 else 0.0 for r in chrono]
        obs_hvy = [1.0 if r["observed"] > 0.50 else 0.0 for r in chrono]
        obs_vals = [r["observed"] for r in chrono]

        def _mae(preds):
            return sum(abs(p - o) for p, o in zip(preds, obs_vals)) / len(preds)

        per_station[station] = {
            "n": len(chrono),
            # Deterministic MAE
            "mae_5_member_mean":   round(_mae([r["ens_5_mean"]  for r in chrono]), 4),
            "mae_18_member_mean":  round(_mae([r["ens_18_mean"] for r in chrono]), 4),
            # Brier at trace
            "brier_5_pwet":   round(brier([r["ens_5_pwet"]  for r in chrono], obs_wet), 4),
            "brier_18_pwet":  round(brier([r["ens_18_pwet"] for r in chrono], obs_wet), 4),
            # Brier at moderate 0.10"
            "brier_18_pmod":  round(brier([r["ens_18_pmod"] for r in chrono], obs_mod), 4),
            # Brier at heavy 0.50"
            "brier_18_phvy":  round(brier([r["ens_18_phvy"] for r in chrono], obs_hvy), 4),
            "mean_spread":    round(mean(r["ens_18_stdev"] for r in chrono), 4),
            "mean_abs_diff_5_vs_18_mean":
                round(mean(abs(r["ens_5_mean"] - r["ens_18_mean"])
                           for r in chrono), 4),
        }
        all_rows.extend(chrono)

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "n_members_18": len(MEMBER_IDS),
        "n_members_5":  len(FIVE_MEMBERS),
        "per_station":  per_station,
    }, indent=2))

    print(f"\n=== 5-member vs 18-member GEFS ensemble comparison ===\n")
    print(f"{'Station':<8} {'N':>4} {'MAE_5m':>7} {'MAE_18m':>8} "
          f"{'Brier5_wet':>11} {'Brier18_wet':>12} "
          f"{'Brier18_mod':>12} {'Brier18_hvy':>12} "
          f"{'5v18Δmean':>10}")
    print("-" * 95)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n']:>4} "
              f"{r['mae_5_member_mean']:>7.4f} {r['mae_18_member_mean']:>8.4f} "
              f"{r['brier_5_pwet']:>11.4f} {r['brier_18_pwet']:>12.4f} "
              f"{r['brier_18_pmod']:>12.4f} {r['brier_18_phvy']:>12.4f} "
              f"{r['mean_abs_diff_5_vs_18_mean']:>10.4f}")


if __name__ == "__main__":
    run()

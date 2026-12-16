"""
gefs_members_driver.py — first analysis of the 5-member GEFS pilot.

Compares at each (station, target_date=init_local_day) at lead 0:
  - Published gefs_mean (operational)
  - Ensemble mean reconstructed from the 5 acquired members
  - Ensemble spread (pstdev across members)
  - P(wet) from members: fraction with daily > 0.01
  - P(>= 0.10"), P(>= 0.25"), P(>= 0.50")

Then checks:
  1. Reconstructed mean ≈ published gefs_mean? Should be close with a
     5-member sample from the full 31-member ensemble, systematic bias
     if small sample biases the estimate.
  2. Ensemble spread vs 3-model disagreement (PR #56 fix) — does the
     TRUE ensemble spread correlate with GEFS mean error better than
     the 3-model proxy?
  3. P(wet) from members — a proper probabilistic forecast; score via
     Brier against observed wet.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
    EXCEEDANCE_THRESHOLDS,
)
from backtest.model_disagreement_spread import (
    _pearson, _spearman, _mid_ranks,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import brier

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "gefs_members_summary.json"
ROWS_LOG     = ROOT / "backtest" / "gefs_members_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MEMBER_IDS = ("gec00", "gep05", "gep15", "gep25", "gep30")


def _members_records() -> dict[str, list[dict]]:
    out = {}
    for mid in MEMBER_IDS:
        out[mid] = [r for r in load_archive(f"gefs_{mid}")
                    if r.get("variable") == "APCP_srf"]
    return out


def run():
    # 1. Load members and build per-member daily accums
    recs = _members_records()
    members_sid = _daily_accum_per_init_member(recs)
    ens = ensemble_statistics(members_sid)

    # 2. Also load published gefs_mean for comparison
    gefs_mean_arch = [r for r in load_archive("gefs_mean")
                      if r.get("variable") == "APCP_srf"]
    gefs_mean_daily = daily_apcp_in_per_model(gefs_mean_arch, "gefs_mean")

    # 3. Observations
    obs = load_observations()

    # Reduce to lead-0 rows per station
    rows = []
    per_station = {}
    for station in sorted(obs.keys()):
        station_obs = obs[station]

        lead0_rows = []
        for (st, init_iso), by_day in ens.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            ens_rec = by_day.get(init_local)
            if not ens_rec or ens_rec["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            o_rec = station_obs.get(init_local)
            if not o_rec or o_rec.get("precip_in") is None:
                continue

            # Published gefs_mean for comparison
            gm_bucket = gefs_mean_daily.get((station, init_iso), {}).get(init_local)
            published_mean = gm_bucket["accum_in"] if gm_bucket else None

            lead0_rows.append({
                "station":           station,
                "target_date":       init_local,
                "ens_mean":          ens_rec["ens_mean"],
                "ens_stdev":         ens_rec["ens_stdev"],
                "p_wet":             ens_rec["p_wet"],
                "p_above_0_10":      ens_rec["p_above_0_10"],
                "p_above_0_25":      ens_rec["p_above_0_25"],
                "p_above_0_50":      ens_rec["p_above_0_50"],
                "min_member":        ens_rec["min_member"],
                "max_member":        ens_rec["max_member"],
                "members":           ens_rec["members"],
                "published_mean":    round(published_mean, 4) if published_mean is not None else None,
                "observed":          o_rec["precip_in"],
                "abs_err_ens":       round(abs(ens_rec["ens_mean"] - o_rec["precip_in"]), 4),
            })

        if len(lead0_rows) < 3:
            continue

        # Reassess "spread predicts error" WITH TRUE ENSEMBLE SPREAD
        spreads = [r["ens_stdev"] for r in lead0_rows]
        abs_errs = [r["abs_err_ens"] for r in lead0_rows]
        wet_obs = [1.0 if r["observed"] > 0.01 else 0.0 for r in lead0_rows]
        p_wets  = [r["p_wet"] for r in lead0_rows]

        # Partial correlation (residualise against wet/dry)
        def _residuals(xs, zs):
            mz = sum(zs) / len(zs)
            mx = sum(xs) / len(xs)
            num = sum((x - mx) * (z - mz) for x, z in zip(xs, zs))
            den = sum((z - mz) ** 2 for z in zs)
            if den == 0:
                return [x - mx for x in xs]
            slope = num / den
            intercept = mx - slope * mz
            return [x - (intercept + slope * z) for x, z in zip(xs, zs)]

        # Published mean vs ensemble mean reconstruction
        published_available = [r for r in lead0_rows if r["published_mean"] is not None]
        if len(published_available) >= 3:
            diffs = [r["ens_mean"] - r["published_mean"] for r in published_available]
            mean_recon_diff = round(sum(diffs) / len(diffs), 4)
            max_recon_diff = round(max(abs(d) for d in diffs), 4)
        else:
            mean_recon_diff = None
            max_recon_diff = None

        resid_s = _residuals(spreads,  wet_obs)
        resid_e = _residuals(abs_errs, wet_obs)

        per_station[station] = {
            "n":            len(lead0_rows),
            "ens_mean_mae": round(mean(abs_errs), 4),
            "mean_spread":  round(mean(spreads), 4),
            "mean_p_wet":   round(mean(p_wets), 3),
            "brier_p_wet":  round(brier(p_wets, wet_obs), 4),
            # True ensemble spread vs error correlations
            "spread_err_pearson_pooled":  round(_pearson(spreads, abs_errs), 3),
            "spread_err_spearman_pooled": round(_spearman(spreads, abs_errs), 3),
            "spread_err_pearson_partial": round(_pearson(resid_s, resid_e), 3),
            # Member-mean vs published-mean sanity
            "ens_mean_vs_published_mean_bias": mean_recon_diff,
            "ens_mean_vs_published_mean_abs_max": max_recon_diff,
        }
        rows.extend(lead0_rows)

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "member_ids":  list(MEMBER_IDS),
        "stations":    sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print(f"\n=== 5-member GEFS pilot ({', '.join(MEMBER_IDS)}) at lead 0 ===\n")
    print(f"{'Station':<8} {'N':>4} {'MAE_ens':>8} {'Spread':>8} "
          f"{'Brier_pwet':>11}  {'r_spread_err':>13}  {'r_partial':>10}  "
          f"{'Δvs_pub':>9}")
    print("-" * 90)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        delta = r["ens_mean_vs_published_mean_bias"]
        delta_s = f"{delta:+.4f}" if delta is not None else "n/a"
        print(f"{st:<8} {r['n']:>4} {r['ens_mean_mae']:>8.4f} "
              f"{r['mean_spread']:>8.4f} {r['brier_p_wet']:>11.4f}  "
              f"{r['spread_err_pearson_pooled']:>+13.3f}  "
              f"{r['spread_err_pearson_partial']:>+10.3f}  {delta_s:>9}")

    print("\n5-member subsample reconstructs the published 31-member mean with")
    print(f"  Δvs_pub = ens_mean - published_mean (should be near zero on average)")


if __name__ == "__main__":
    run()

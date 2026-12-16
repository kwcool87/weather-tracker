"""
ensemble_vs_csg_driver.py — apply ensemble statistics AND CSG EMOS
to the 5-member GEFS archive, then compare probabilistic forecasts
on matched samples.

Variants:
  raw_ensemble_p_wet : fraction of members with daily > 0.01"
  ensemble_mean      : deterministic from member mean
  ensemble_median    : deterministic from member median
  csg_emos           : CSG distribution fit on (forecast_mean, observed)
                        via walk-forward with MIN_TRAIN_N=20

Scores:
  deterministic → MAE
  probabilistic → Brier at 0.01 (trace) and CRPS (numerical)
  threshold detection → POD/FAR/CSI at 0.10"

Produces matched samples where ALL variants have forecasts and an
observation.

Walk-forward discipline: CSG coefficients are fit on days before the
current target date; ensemble statistics are just computed on today.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.csg_emos import CSGDist, crps_csg, fit_csg_coefficients
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    brier, contingency_table, pod, far, csi, mae, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "ensemble_vs_csg_summary.json"
ROWS_LOG     = ROOT / "backtest" / "ensemble_vs_csg_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 20
MEMBER_IDS = ("gec00", "gep05", "gep15", "gep25", "gep30")


def run():
    # Load members
    recs = {}
    for mid in MEMBER_IDS:
        recs[mid] = [r for r in load_archive(f"gefs_{mid}")
                     if r.get("variable") == "APCP_srf"]
    members_sid = _daily_accum_per_init_member(recs)
    ens = ensemble_statistics(members_sid)
    obs = load_observations()

    rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        station_obs = obs[station]

        # Build chronological list of (target_date, ensemble record, observed)
        chrono = []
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
            chrono.append({
                "target_date": init_local,
                "members":     list(ens_rec["members"].values()),
                "ens_mean":    ens_rec["ens_mean"],
                "ens_stdev":   ens_rec["ens_stdev"],
                "p_wet":       ens_rec["p_wet"],
                "observed":    o_rec["precip_in"],
            })
        chrono.sort(key=lambda r: r["target_date"])

        if len(chrono) < MIN_TRAIN_N + 10:
            continue

        # Walk-forward CSG fit
        # Variants collected post-training
        v_pwet_raw = []       # raw member-fraction p_wet
        v_ens_mean = []
        v_ens_median = []
        v_csg_pwet = []       # CSG P(>trace)
        v_csg_pmod = []       # CSG P(>0.10)
        v_csg_crps = []       # per-day CSG CRPS
        v_ens_crps = []       # per-day pseudo-CRPS from ensemble (discrete)
        observed_wet = []
        observed_mod = []
        observed_vals = []
        n_eval = 0

        # Cache CSG coefficients: refit only every REFIT_EVERY days.
        # Walk-forward discipline is preserved because we always use
        # coefficients fit on data BEFORE the current eval day.
        REFIT_EVERY = 10
        cached_coefs = None
        last_fit_i   = None

        for i, r in enumerate(chrono):
            members = r["members"]
            median_member = median(members)
            if i < MIN_TRAIN_N:
                continue
            if cached_coefs is None or (i - last_fit_i) >= REFIT_EVERY:
                train_fs = [c["ens_mean"] for c in chrono[:i]]
                train_os = [c["observed"] for c in chrono[:i]]
                cached_coefs = fit_csg_coefficients(
                    train_fs, train_os, delta=0.5, n_iter=20)
                last_fit_i = i
            coefs = cached_coefs
            a0, a1, b0, b1 = coefs
            mu    = a0 + a1 * r["ens_mean"]
            sigma = b0 + b1 * r["ens_mean"]
            csg = CSGDist(mu, max(0.01, sigma), 0.5)

            v_pwet_raw.append(r["p_wet"])
            v_ens_mean.append(r["ens_mean"])
            v_ens_median.append(median_member)
            v_csg_pwet.append(1.0 - csg.cdf(0.01))
            v_csg_pmod.append(1.0 - csg.cdf(0.10))
            v_csg_crps.append(crps_csg(csg, r["observed"]))

            # Pseudo-CRPS from the ensemble: numeric integral of
            # [F_ens(x) - 1{x>=o}]² dx where F_ens(x) = fraction of
            # members ≤ x.
            def _f_ens(x):
                if not members:
                    return 0.0
                return sum(1 for v in members if v <= x) / len(members)
            _dx = 0.01
            _total = 0.0
            x = 0.0
            x_max = max(5.0, max(members) * 2)
            while x <= x_max:
                indicator = 1.0 if x >= r["observed"] else 0.0
                _total += (_f_ens(x) - indicator) ** 2 * _dx
                x += _dx
            v_ens_crps.append(_total)

            observed_wet.append(1.0 if r["observed"] > 0.01 else 0.0)
            observed_mod.append(1.0 if r["observed"] > 0.10 else 0.0)
            observed_vals.append(r["observed"])
            n_eval += 1

            rows.append({
                "station": station, "target_date": r["target_date"],
                "observed": r["observed"],
                "n_train": i,
                "ens_mean":     r["ens_mean"],
                "ens_median":   median_member,
                "ens_pwet":     r["p_wet"],
                "csg_mu":       round(mu, 4), "csg_sigma": round(sigma, 4),
                "csg_pwet":     round(1 - csg.cdf(0.01), 3),
                "csg_pmod":     round(1 - csg.cdf(0.10), 3),
                "csg_q50":      round(csg.quantile(0.50), 3),
            })

        if n_eval < 5:
            continue

        # Score
        def _det_mae(preds): return mae(preds, observed_vals)
        def _det_csi(preds, t):
            tt = contingency_table(preds, observed_vals, t)
            return csi(tt)

        per_station[station] = {
            "n_eval":    n_eval,
            "ensemble_mean_mae":      round(_det_mae(v_ens_mean), 4),
            "ensemble_median_mae":    round(_det_mae(v_ens_median), 4),
            "brier_ens_pwet":         round(brier(v_pwet_raw, observed_wet), 4),
            "brier_csg_pwet":         round(brier(v_csg_pwet, observed_wet), 4),
            "brier_csg_pmod":         round(brier(v_csg_pmod, observed_mod), 4),
            "mean_crps_csg":          round(sum(v_csg_crps) / n_eval, 4),
            "mean_crps_ens":          round(sum(v_ens_crps) / n_eval, 4),
            "csi_ens_mean_0_10":      round(_det_csi(v_ens_mean, 0.10), 3),
            "csi_ens_median_0_10":    round(_det_csi(v_ens_median, 0.10), 3),
        }

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "member_ids": list(MEMBER_IDS),
        "n_members":  len(MEMBER_IDS),
        "per_station": per_station,
    }, indent=2))

    print(f"\n=== Ensemble statistics vs CSG EMOS "
          f"({len(MEMBER_IDS)}-member subsample, lead 0) ===\n")
    print(f"{'Station':<8} {'N':>4} {'EnsMean':>8} {'EnsMed':>7} "
          f"{'Brier_ens':>10} {'Brier_csg':>10} "
          f"{'CRPS_ens':>9} {'CRPS_csg':>9} {'CSI_mean':>9}")
    print("-" * 90)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n_eval']:>4} {r['ensemble_mean_mae']:>8.4f} "
              f"{r['ensemble_median_mae']:>7.4f} "
              f"{r['brier_ens_pwet']:>10.4f} {r['brier_csg_pwet']:>10.4f} "
              f"{r['mean_crps_ens']:>9.4f} {r['mean_crps_csg']:>9.4f} "
              f"{r['csi_ens_mean_0_10']:>9.3f}")


if __name__ == "__main__":
    run()

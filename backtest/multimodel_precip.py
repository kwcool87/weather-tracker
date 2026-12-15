"""
multimodel_precip.py — multi-model precipitation blending at the 4 replica
ASOS stations (CMH, DAY, IND, SPI) using HRRR + GFS daily totals
(local-ET day, lead 0 only, MIN_COVERAGE_HOURS gate).

NBM-as-amount was dropped: the record my fetcher selected
(`APCP:surface:0-1 hour acc fcst:prob >0.254:prob fcst 255/255`) is
probability-of-exceeding-trace, not deterministic QPF. See
`multimodel_nbm_pop.py` for its proper evaluation as a P(wet) signal.
Re-acquiring NBM's deterministic QPF record is a follow-up.

Variants scored against the shared matched-sample population
(days where BOTH HRRR and GFS have ≥MIN_COVERAGE_HOURS hours AND a
non-null MRMS observation exists):

  hrrr_raw         - deterministic HRRR total
  gfs_raw          - deterministic GFS total
  equal_blend      - arithmetic mean of (hrrr, gfs)
  bias_corrected   - each model shifted by walk-forward mean bias, then
                     arithmetic mean
  skill_weighted   - weighted mean, weight ∝ 1/(MAE_training + 0.05);
                     shrunk toward equal weights (k=20) per MIN_N=20 rule

Metrics: MAE, bias, POD/FAR/CSI at trace (0.01") & moderate (0.10"),
per station.

Walk-forward discipline: training uses only (station, target_date) pairs
where target_date < current. No future leakage.

Writes backtest/multimodel_precip_summary.json and
backtest/multimodel_precip_rows.jsonl.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from backtest.archive_loader import load_archive, load_observations
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, brier,
    THRESHOLD_TRACE, THRESHOLD_MODERATE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "multimodel_precip_summary.json"
ROWS_LOG     = ROOT / "backtest" / "multimodel_precip_rows.jsonl"

MIN_TRAIN_N = 20
SHRINK_K    = 20
REG_MAE     = 0.05


def _lead_zero_rows(daily_by_init: dict, station: str) -> dict[str, float]:
    """
    For a single station, return {target_date: forecast_in} using only
    init cycles whose init-day == target-day (lead 0) and with full-day
    coverage.

    daily_by_init is keyed (station, init_iso). We pick for each
    target_date the forecast coming from the init whose local-ET day
    matches target_date.
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/Indiana/Indianapolis")
    out: dict[str, float] = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket:
            continue
        if bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 3)
    return out


def _skill_weights(models: list[str], per_model_errors: dict[str, list[float]]) -> dict[str, float]:
    """
    Compute skill weights ∝ 1/(MAE + REG_MAE), shrunk toward equal weights
    with shrinkage parameter k=SHRINK_K.
    """
    equal = 1.0 / len(models)
    weights: dict[str, float] = {}
    for m in models:
        errs = per_model_errors.get(m, [])
        n = len(errs)
        if n < MIN_TRAIN_N:
            # Fall back to equal weight for untested model
            weights[m] = equal
            continue
        model_mae = sum(errs) / n
        raw_w = 1.0 / (model_mae + REG_MAE)
        # Shrinkage: alpha = n/(n+k), toward equal weight
        alpha = n / (n + SHRINK_K)
        weights[m] = alpha * raw_w + (1 - alpha) * equal
    # Normalize
    total = sum(weights.values())
    if total == 0:
        return {m: equal for m in models}
    return {m: w / total for m, w in weights.items()}


def run():
    # Load & aggregate per model, applying each model's APCP accumulation
    # semantics (HRRR cumulative since init, GFS 6-hour windowed cumulative —
    # see backtest/apcp_semantics.py). NBM intentionally omitted: the
    # record my acquisition selected is P(wet > 0.254 mm), not QPF.
    daily_by_model: dict[str, dict] = {}
    for model in ("hrrr", "gfs"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)

    obs = load_observations()

    stations = sorted(obs.keys())
    all_scored_rows: list[dict] = []
    per_station_summary: dict = {}

    for station in stations:
        # For each model, get {target_date: forecast_in} at lead 0
        per_model_fx = {
            m: _lead_zero_rows(daily_by_model[m], station)
            for m in ("hrrr", "gfs")
        }
        station_obs = obs.get(station, {})

        # Matched target dates: both models AND an observation
        common_dates = sorted(
            set(per_model_fx["hrrr"].keys())
            & set(per_model_fx["gfs"].keys())
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(common_dates) < MIN_TRAIN_N + 10:
            continue

        # Walk-forward: for each target_date i, train on dates 0..i-1
        station_rows: list[dict] = []
        running_errs = {"hrrr": [], "gfs": []}
        running_biases = {"hrrr": [], "gfs": []}

        for i, d in enumerate(common_dates):
            f_hrrr = per_model_fx["hrrr"][d]
            f_gfs  = per_model_fx["gfs"][d]
            o      = station_obs[d]["precip_in"]

            # Build variants using TRAINING set only (running stats before i)
            # Equal blend — no training required
            equal_blend = (f_hrrr + f_gfs) / 2.0

            # Bias corrected — subtract per-model mean bias from training
            if i >= MIN_TRAIN_N:
                b_hrrr = sum(running_biases["hrrr"]) / len(running_biases["hrrr"])
                b_gfs  = sum(running_biases["gfs"])  / len(running_biases["gfs"])
                bc_hrrr = max(0.0, f_hrrr - b_hrrr)
                bc_gfs  = max(0.0, f_gfs  - b_gfs)
                bias_corrected = (bc_hrrr + bc_gfs) / 2.0
            else:
                bias_corrected = equal_blend

            # Skill weighted
            weights = _skill_weights(["hrrr", "gfs"], running_errs)
            skill_weighted = (weights["hrrr"] * f_hrrr
                              + weights["gfs"]  * f_gfs)

            station_rows.append({
                "station":    station,
                "target_date": d,
                "n_train":    i,
                "observed":   o,
                "hrrr":       f_hrrr,
                "gfs":        f_gfs,
                "equal":      round(equal_blend, 3),
                "biascorr":   round(bias_corrected, 3),
                "skillwt":    round(skill_weighted, 3),
                "weights":    {k: round(v, 3) for k, v in weights.items()},
            })

            # Update running stats AFTER making the prediction
            for m, fx_val in (("hrrr", f_hrrr), ("gfs", f_gfs)):
                running_errs[m].append(abs(fx_val - o))
                running_biases[m].append(fx_val - o)

        all_scored_rows.extend(station_rows)

        # Score ONLY rows where bias correction actually used a trained
        # model (i >= MIN_TRAIN_N) — so all variants score the same days
        eval_rows = [r for r in station_rows if r["n_train"] >= MIN_TRAIN_N]
        if len(eval_rows) < 10:
            continue

        observed = [r["observed"] for r in eval_rows]
        variant_scores = {}
        for v_key, v_label in [
            ("hrrr",     "hrrr_raw"),
            ("gfs",      "gfs_raw"),
            ("equal",    "equal_blend"),
            ("biascorr", "bias_corrected"),
            ("skillwt",  "skill_weighted"),
        ]:
            preds = [r[v_key] for r in eval_rows]
            tt_trace = contingency_table(preds, observed, THRESHOLD_TRACE)
            tt_mod   = contingency_table(preds, observed, THRESHOLD_MODERATE)
            # Brier at trace (binary "did it rain at all"): interpret
            # forecast rain amount as a soft probability via clipped
            # indicator — this is a placeholder. For proper probabilistic
            # scoring we need the two-stage p_wet layered on top. Here
            # we report Brier of {1 if forecast > 0.01 else 0} vs {1 if
            # observed > 0.01 else 0} — effectively the same as hit rate.
            # Report MAE and detection stats as the primary metrics.
            variant_scores[v_label] = {
                "mae":    round(mae(preds, observed), 4),
                "bias":   round(bias(preds, observed), 4),
                "pod_trace":    round(pod(tt_trace), 3),
                "far_trace":    round(far(tt_trace), 3),
                "csi_trace":    round(csi(tt_trace), 3),
                "pod_moderate": round(pod(tt_mod),   3),
                "far_moderate": round(far(tt_mod),   3),
                "csi_moderate": round(csi(tt_mod),   3),
            }

        per_station_summary[station] = {
            "n_eval": len(eval_rows),
            "n_train_start": MIN_TRAIN_N,
            "variants": variant_scores,
        }

    # Persist
    with open(ROWS_LOG, "w") as fp:
        for r in all_scored_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_summary.keys()),
        "summary":  per_station_summary,
    }, indent=2))

    # Print
    print("\n=== Multi-model precipitation blending at lead 0 ===\n")
    print(f"{'Station':<8} {'Variant':<18} {'N':>4} {'MAE':>7} {'Bias':>7} "
          f"{'POD':>6} {'FAR':>6} {'CSI':>6}")
    print("-" * 70)
    for station in sorted(per_station_summary.keys()):
        rec = per_station_summary[station]
        for v_label in ("hrrr_raw", "gfs_raw",
                        "equal_blend", "bias_corrected", "skill_weighted"):
            vs = rec["variants"][v_label]
            marker = ""
            # Highlight best MAE per station
            best_mae = min(rec["variants"][k]["mae"] for k in rec["variants"])
            if vs["mae"] == best_mae:
                marker = "  *best"
            print(f"{station:<8} {v_label:<18} {rec['n_eval']:>4} "
                  f"{vs['mae']:>7.4f} {vs['bias']:>+7.4f} "
                  f"{vs['pod_trace']:>6.2f} {vs['far_trace']:>6.2f} "
                  f"{vs['csi_trace']:>6.2f}{marker}")
        print()


if __name__ == "__main__":
    run()

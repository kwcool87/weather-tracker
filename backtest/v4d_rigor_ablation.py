"""
v4d_rigor_ablation.py — statistical rigor + feature ablation on
the conditional-bias-for-temperature finding from PR #52.

Part 1 — Block-bootstrap CI for V4d-vs-V1b MAE difference per station.

Scientific-safeguards directive: "Account for multiple comparisons
when making confirmatory statistical claims." 8 cells tested; apply
Bonferroni-style p-value threshold of 0.05/8 = 0.00625.

Part 2 — Feature ablation.

Hypothesis: one of {CAPE, PWAT, wind, dewpoint} is doing most of the
work. Rerun V4d with each feature individually dropped. If dropping
feature X restores V4d to V1b, X is the key predictor.

Both parts share the walk-forward harness in
conditional_bias_temperature.py. Result written to
backtest/v4d_rigor_summary.json.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.conditional_bias_temperature import (
    _daily_tmp_from_hrrr, MIN_TRAIN_N, MIN_COND_N,
)
from backtest.precip_atmo_predictors import (
    _daily_atmo_stats, _ridge_fit, _standardize, FEATURE_NAMES,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "v4d_rigor_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

BLOCK_LEN = 7
N_BOOTSTRAP = 1000
SEED = 20261216


def _apply_ridge(coefs: list[float], standardized_x: list[float]) -> float:
    if not coefs:
        return 0.0
    return coefs[0] + sum(c * xi for c, xi in zip(coefs[1:], standardized_x))


def _walk_forward_errors(chrono: list[dict], feature_names: list[str]
                         ) -> tuple[list[float], list[float], list[float]]:
    """Returns (raw_errs, v1b_errs, v4d_errs) in chrono order."""
    raw, v1b, v4d = [], [], []
    for i, r in enumerate(chrono):
        if i < MIN_TRAIN_N:
            continue
        train = chrono[:i]
        train_biases = [t["forecast"] - t["observed"] for t in train]
        mean_bias = mean(train_biases)
        v1b_pred = r["forecast"] - mean_bias

        if i >= MIN_COND_N and feature_names:
            train_X = [[t["features"][FEATURE_NAMES.index(f)] for f in feature_names]
                       for t in train]
            X_std, means_f, stds_f = _standardize(train_X)
            coefs = _ridge_fit(X_std, train_biases, l2=0.5)
            x_today = [r["features"][FEATURE_NAMES.index(f)] for f in feature_names]
            x_today_std = [(x_today[j] - means_f[j]) / stds_f[j]
                           for j in range(len(means_f))]
            pred_bias = _apply_ridge(coefs, x_today_std)
            v4d_pred = r["forecast"] - pred_bias
        else:
            v4d_pred = v1b_pred

        raw.append(r["forecast"] - r["observed"])
        v1b.append(v1b_pred - r["observed"])
        v4d.append(v4d_pred - r["observed"])
    return raw, v1b, v4d


def _mae(errs: list[float]) -> float:
    return sum(abs(e) for e in errs) / len(errs) if errs else 0.0


def _block_bootstrap_mae_diff(a: list[float], b: list[float],
                                block_len: int = BLOCK_LEN,
                                n_boot: int = N_BOOTSTRAP) -> dict:
    """Paired block-bootstrap on MAE(a) - MAE(b). Returns {mean, lo, hi, p}.

    p is 2-sided fraction of bootstrap diffs with sign opposite to point
    estimate, approximating a null-hypothesis p-value.
    """
    rng = random.Random(SEED)
    n = len(a)
    if n < block_len:
        block_len = 1
    diffs = []
    point_diff = _mae(a) - _mae(b)
    n_blocks = n // block_len
    for _ in range(n_boot):
        resampled_a, resampled_b = [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            resampled_a.extend(a[start:start + block_len])
            resampled_b.extend(b[start:start + block_len])
        diffs.append(_mae(resampled_a) - _mae(resampled_b))
    diffs.sort()
    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot) - 1
    # 2-sided p: fraction of diffs with sign opposite to point_diff
    # (accounting for exact zeros)
    if point_diff < 0:
        p_count = sum(1 for d in diffs if d >= 0)
    elif point_diff > 0:
        p_count = sum(1 for d in diffs if d <= 0)
    else:
        p_count = sum(1 for d in diffs if d != 0)
    return {
        "point_diff":  round(point_diff, 3),
        "ci_95_lo":    round(diffs[lo_idx],  3),
        "ci_95_hi":    round(diffs[hi_idx],  3),
        "p_bootstrap": round(2 * p_count / n_boot, 4),
    }


def _build_chrono_for_station(station: str, variable: str, tmp_daily, atmo, obs):
    chrono = []
    for (st, init_iso), by_day in tmp_daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket:
            continue
        atmo_rec = atmo.get((station, init_iso), {}).get(init_local)
        if not atmo_rec:
            continue
        features = [atmo_rec.get(f) for f in FEATURE_NAMES]
        if None in features:
            continue
        obs_rec = obs.get(station, {}).get(init_local)
        if not obs_rec:
            continue
        obs_var = "high" if variable == "high_f" else "low"
        if obs_rec.get(obs_var) is None:
            continue
        chrono.append({
            "target_date": init_local,
            "forecast":    bucket[variable],
            "observed":    obs_rec[obs_var],
            "features":    features,
        })
    chrono.sort(key=lambda r: r["target_date"])
    return chrono


def run():
    archive = load_archive("hrrr")
    tmp_daily = _daily_tmp_from_hrrr(archive)
    atmo = _daily_atmo_stats(archive)
    obs = load_observations()

    rigor_summary = {}
    ablation_summary = {}
    n_tests = 0

    for variable in ("high_f", "low_f"):
        rigor_summary[variable] = {}
        ablation_summary[variable] = {}
        for station in sorted(obs.keys()):
            chrono = _build_chrono_for_station(
                station, variable, tmp_daily, atmo, obs)
            if len(chrono) < MIN_COND_N + 10:
                continue

            # Part 1 — block-bootstrap V4d-vs-V1b with ALL features
            raw, v1b, v4d = _walk_forward_errors(chrono, FEATURE_NAMES)
            diff = _block_bootstrap_mae_diff(
                [abs(e) for e in v4d], [abs(e) for e in v1b])
            rigor_summary[variable][station] = {
                "n":       len(raw),
                "raw_mae": round(_mae(raw), 3),
                "v1b_mae": round(_mae(v1b), 3),
                "v4d_mae": round(_mae(v4d), 3),
                **diff,
            }
            n_tests += 1

            # Part 2 — leave-one-out ablation (only run if V4d-vs-V1b <0)
            if diff["point_diff"] >= 0:
                # V4d didn't help here; ablation uninformative
                continue
            ablation_summary[variable][station] = {}
            for drop_feature in FEATURE_NAMES:
                remaining = [f for f in FEATURE_NAMES if f != drop_feature]
                raw_a, v1b_a, v4d_a = _walk_forward_errors(chrono, remaining)
                ablation_summary[variable][station][f"drop_{drop_feature}"] = {
                    "v4d_mae":    round(_mae(v4d_a), 3),
                    "delta_vs_full_v4d": round(_mae(v4d_a) - _mae(v4d), 3),
                }

    # Multiple-comparison threshold
    bonf_p = 0.05 / n_tests if n_tests > 0 else 0.05

    SUMMARY_PATH.write_text(json.dumps({
        "n_tests":               n_tests,
        "bonferroni_threshold":  round(bonf_p, 5),
        "rigor":                 rigor_summary,
        "ablation":              ablation_summary,
    }, indent=2))

    print("\n=== V4d vs V1b — block-bootstrap confidence intervals ===\n")
    print(f"Multiple-comparison threshold (Bonferroni): {bonf_p:.4f} (0.05/{n_tests})\n")
    print(f"{'Var':<7} {'Station':<8} {'N':>4} {'V1bMAE':>7} {'V4dMAE':>7} "
          f"{'Diff':>7} {'95%CI':>18} {'p':>6}  Sig?")
    print("-" * 85)
    for variable in ("high_f", "low_f"):
        for st in sorted(rigor_summary[variable].keys()):
            r = rigor_summary[variable][st]
            sig = ("yes@Bonf" if r["p_bootstrap"] < bonf_p
                   else "yes@0.05" if r["p_bootstrap"] < 0.05
                   else "n.s.")
            ci_s = f"[{r['ci_95_lo']:+.3f}, {r['ci_95_hi']:+.3f}]"
            print(f"{variable:<7} {st:<8} {r['n']:>4} "
                  f"{r['v1b_mae']:>7.3f} {r['v4d_mae']:>7.3f} "
                  f"{r['point_diff']:>+7.3f} {ci_s:>18} {r['p_bootstrap']:>6.3f}  {sig}")

    print("\n=== Feature ablation (leave-one-out) — only cells where V4d beat V1b ===\n")
    for variable in ("high_f", "low_f"):
        for st in sorted(ablation_summary[variable].keys()):
            full_v4d = rigor_summary[variable][st]["v4d_mae"]
            print(f"\n{variable} @ {st} (full V4d MAE = {full_v4d:.3f}):")
            for key, rec in sorted(ablation_summary[variable][st].items(),
                                      key=lambda kv: -kv[1]["delta_vs_full_v4d"]):
                print(f"  {key}: V4d MAE = {rec['v4d_mae']:.3f}  "
                      f"(Δ = {rec['delta_vs_full_v4d']:+.3f})")


if __name__ == "__main__":
    run()

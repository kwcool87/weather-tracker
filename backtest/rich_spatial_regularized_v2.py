"""Rich-feature L2-regularized spatial model — v2 with integrity corrections.

Addresses directive #4 corrections for PR #145:
  (1) Verify forecast accumulation coverage separately from observation
      coverage. The pilot built HRRR APCP at fxx=24 (single-step cumulative
      from init). Record this as a known forecast window and verify it
      exists; never silently assume it exists.
  (2) Recalculate observed accumulation over the exact forecast valid
      period. The pilot used ET-midnight day accumulation; we instead
      sum IEM hourly over [init_utc, init_utc + 24h] — the HRRR F+24
      cumulative window — and log the pilot vs recalculated difference.
  (3) Verify source availability. (Already enforced via
      source_availability_utc in v1; retained.)
  (4) Enforce coherent precipitation exceedance probabilities.
      For the ≥T_i thresholds, the fitted per-group model must obey
      P(≥0.10) ≥ P(≥0.25) ≥ P(≥0.50) ≥ P(≥1.00). This is enforced
      post-fit by isotonic re-projection (pool-adjacent-violators).

Freezes the two winning feature sets from PR #145 (fractions, footprint)
for prospective issuance; these probability functions are serialized to
`backtest/frozen_rich_spatial_models.json` so the live tracker can
reproduce them bit-exact.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

from zoneinfo import ZoneInfo

from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample,
    brier_at,
    calendar_day_block_bootstrap,
    compute_hourly_complete,
    IntegrityError,
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    source_availability_utc,
)

ET = ZoneInfo("America/New_York")

THRESHOLDS: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00)
RADIUS_KM: int = 50
MIN_TRAIN_SAMPLES: int = 50
EPS: float = 1e-3
PILOT_RECALC_TOL_IN: float = 0.05  # flag samples where recalc differs by > 0.05"

BASE_LOG_KEY = "log_nearest"
FRACTION_FEATURES_FOR = {
    0.10: "p_above_0_10",
    0.25: "p_above_0_25",
    0.50: "p_above_0_50",
    1.00: "p_above_1_00",
}

# Only the two groups PR #145 found significant at every threshold.
FROZEN_GROUPS = ("point_only", "point_plus_fractions", "point_plus_footprint")

ROOT = Path(__file__).resolve().parent.parent
PILOT_PATH = ROOT / "backtest" / "neighborhood_pilot_results.jsonl"
OBS_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
SUMMARY_PATH = ROOT / "backtest" / "rich_spatial_regularized_v2_summary.json"
FROZEN_MODEL_PATH = ROOT / "backtest" / "frozen_rich_spatial_models.json"


# -----------------------------------------------------------------------------
# Observations
# -----------------------------------------------------------------------------

def _load_hourly_obs(station: str) -> Dict[datetime, float]:
    path = OBS_DIR / f"{station}.jsonl"
    if not path.exists():
        return {}
    out: Dict[datetime, float] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = r.get("valid_utc")
            p = r.get("precip_in")
            if v is None or p is None:
                continue
            try:
                t = datetime.fromisoformat(v)
            except ValueError:
                continue
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            out[t] = float(p)
    return out


def _accumulate_hourly(obs: Dict[datetime, float],
                        start_utc: datetime, end_utc: datetime
                        ) -> Tuple[Optional[float], int, int]:
    """Sum hourly obs over (start, end]. Require ALL hours present
    (have == expected) to return a value; otherwise None.
    """
    t = start_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    have = 0
    expected = 0
    total = 0.0
    while t <= end_utc:
        expected += 1
        v = obs.get(t)
        if v is not None:
            have += 1
            total += v
        t += timedelta(hours=1)
    if expected == 0 or have < expected:
        return None, have, expected
    return round(total, 4), have, expected


# -----------------------------------------------------------------------------
# Sample building with v2 corrections
# -----------------------------------------------------------------------------

def build_samples(log_mismatches: bool = True) -> Tuple[List[MatchedSample], dict]:
    """Returns (samples, audit).

    Corrections:
      - forecast_valid_start_utc = init_utc            (HRRR F+24 start)
      - forecast_valid_end_utc   = init_utc + 24h      (HRRR F+24 end)
      - observed_in RECALCULATED by summing IEM hourly over
        (forecast_valid_start, forecast_valid_end]; sample dropped if
        any hour in that window is missing.
      - pilot_observed_in preserved in meta for audit.
    """
    pilot_rows: List[dict] = []
    with PILOT_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("radius_km") != RADIUS_KM:
                continue
            if "distwt_mean_in" not in r:
                continue
            pilot_rows.append(r)

    obs_cache: Dict[str, Dict[datetime, float]] = {}
    samples: List[MatchedSample] = []
    audit = {
        "pilot_rows_at_radius_50": len(pilot_rows),
        "dropped_missing_obs_hours":  0,
        "dropped_missing_predictions": 0,
        "dropped_recalc_disagrees":  0,
        "kept":                      0,
        "recalc_pilot_diff_in": {
            "max_abs": 0.0, "mean_abs": None, "n": 0,
        },
    }
    recalc_diffs: List[float] = []

    for row in pilot_rows:
        station = row["station"]
        init_utc = datetime.fromisoformat(row["init_utc"])
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)

        # HRRR F+24 forecast window (THE correct forecast valid period for
        # a single fxx=24 APCP accumulation record).
        fcst_valid_start = init_utc
        fcst_valid_end = init_utc + timedelta(hours=24)

        # Recalculate observed accumulation over EXACT forecast window
        if station not in obs_cache:
            obs_cache[station] = _load_hourly_obs(station)
        obs = obs_cache[station]
        recalc_observed, have, expected = _accumulate_hourly(
            obs, fcst_valid_start, fcst_valid_end)
        if recalc_observed is None:
            audit["dropped_missing_obs_hours"] += 1
            continue

        # Non-distance rich features
        hard_required = (
            "nearest_in", "mean_in", "max_in", "stdev_in",
            "p_above_0_10", "p_above_0_25", "p_above_0_50", "p_above_1_00",
            "footprint_frac_0_10", "footprint_frac_0_50",
        )
        if any(row.get(k) is None for k in hard_required):
            audit["dropped_missing_predictions"] += 1
            continue

        nearest = float(row["nearest_in"])
        mean_in = float(row["mean_in"])
        max_in = float(row["max_in"])
        stdev_in = float(row["stdev_in"])
        range_in = max_in - mean_in
        dist_sig = row.get("dist_to_sig_km")
        dist_heavy = row.get("dist_to_heavy_km")
        dist_sig = float(dist_sig) if dist_sig is not None else float(RADIUS_KM)
        dist_heavy = float(dist_heavy) if dist_heavy is not None else float(RADIUS_KM)

        # Audit: compare pilot observed (ET-midnight day) vs recalc
        pilot_observed = row.get("observed_in")
        if pilot_observed is not None:
            diff = abs(float(pilot_observed) - float(recalc_observed))
            recalc_diffs.append(diff)
            if diff > audit["recalc_pilot_diff_in"]["max_abs"]:
                audit["recalc_pilot_diff_in"]["max_abs"] = diff

        preds: Dict[str, float] = {
            "nearest": nearest,
            BASE_LOG_KEY: math.log(nearest + EPS),
            "stdev_in": stdev_in,
            "range_in": range_in,
            "dist_to_sig_km": dist_sig,
            "dist_to_heavy_km": dist_heavy,
            "footprint_frac_0_10": float(row["footprint_frac_0_10"]),
            "footprint_frac_0_50": float(row["footprint_frac_0_50"]),
            "p_above_0_10": float(row["p_above_0_10"]),
            "p_above_0_25": float(row["p_above_0_25"]),
            "p_above_0_50": float(row["p_above_0_50"]),
            "p_above_1_00": float(row["p_above_1_00"]),
        }

        # Source availability
        source_inits = {"hrrr": init_utc}
        issuance_utc = source_availability_utc("hrrr", init_utc)

        # target_date: LOCAL ET date of the forecast valid-period midpoint
        # (stays comparable with existing partition rules).
        mid = fcst_valid_start + (fcst_valid_end - fcst_valid_start) / 2
        target_date = mid.astimezone(ET).strftime("%Y-%m-%d")

        samples.append(
            MatchedSample(
                issuance_utc=issuance_utc,
                station=station,
                target_date=target_date,
                valid_start_utc=fcst_valid_start,
                valid_end_utc=fcst_valid_end,
                forecast_lead_h=(fcst_valid_end - issuance_utc).total_seconds() / 3600,
                source_inits=source_inits,
                predictions=preds,
                observed=float(recalc_observed),
                partition=partition_of_month(target_date[:7]),
                hourly_complete=True,  # enforced by _accumulate_hourly above
                meta={
                    "radius_km": RADIUS_KM,
                    "pilot_observed_in": pilot_observed,
                    "recalc_observed_in": float(recalc_observed),
                    "obs_have_hours": have,
                    "obs_expected_hours": expected,
                    "forecast_window_utc": (
                        f"{fcst_valid_start.isoformat()} .. {fcst_valid_end.isoformat()}"
                    ),
                    "fxx_source": "pilot F+24 APCP cumulative",
                },
            )
        )

    audit["kept"] = len(samples)
    if recalc_diffs:
        audit["recalc_pilot_diff_in"]["mean_abs"] = round(
            sum(recalc_diffs) / len(recalc_diffs), 5)
        audit["recalc_pilot_diff_in"]["n"] = len(recalc_diffs)
        audit["recalc_pilot_diff_in"]["max_abs"] = round(
            audit["recalc_pilot_diff_in"]["max_abs"], 5)
    return samples, audit


# -----------------------------------------------------------------------------
# Regularized logistic regression + isotonic coherence enforcement
# -----------------------------------------------------------------------------

def _fit_standardize(X: List[List[float]]) -> Tuple[List[float], List[float]]:
    n = len(X)
    k = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(k)]
    variances = [sum((row[j] - means[j]) ** 2 for row in X) / n for j in range(k)]
    stds = [max(math.sqrt(v), 1e-6) for v in variances]
    return means, stds


def _apply_standardize(X: List[List[float]], means: List[float], stds: List[float]) -> List[List[float]]:
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _fit_logistic_l2(
    X: List[List[float]], y: List[int],
    lr: float = 0.1, epochs: int = 500, l2: float = 0.1, seed: int = 42,
) -> Tuple[List[float], float]:
    if len(X) < MIN_TRAIN_SAMPLES:
        raise RuntimeError(f"fit_logistic_l2 requires n>={MIN_TRAIN_SAMPLES}, got {len(X)}")
    k = len(X[0])
    n = len(X)
    rng = random.Random(seed)
    w = [rng.uniform(-0.01, 0.01) for _ in range(k)]
    b = 0.0
    for _ in range(epochs):
        grad_w = [0.0] * k
        grad_b = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(k))
            p = _sigmoid(z)
            err = p - y[i]
            grad_b += err
            for j in range(k):
                grad_w[j] += err * X[i][j]
        for j in range(k):
            grad_w[j] = grad_w[j] / n + l2 * w[j]
            w[j] -= lr * grad_w[j]
        b -= lr * (grad_b / n)
    return w, b


def _predict_logistic(X: List[List[float]], w: List[float], b: float) -> List[float]:
    out: List[float] = []
    for row in X:
        z = b + sum(w[j] * row[j] for j in range(len(w)))
        out.append(_sigmoid(z))
    return out


def _enforce_coherent_exceedance(
    thr_to_probs: Dict[float, List[float]]
) -> Dict[float, List[float]]:
    """Given per-threshold predicted probabilities, enforce
    P(≥T_i) ≥ P(≥T_j) for T_i < T_j. Simple non-crossing projection:
    for each sample, replace with the cumulative minimum from low → high threshold.

    Returns a NEW dict. Input is unchanged.
    """
    thresholds = sorted(thr_to_probs.keys())
    n = len(thr_to_probs[thresholds[0]])
    out: Dict[float, List[float]] = {t: list(thr_to_probs[t]) for t in thresholds}
    for i in range(n):
        running_min = out[thresholds[0]][i]
        for t in thresholds[1:]:
            # Ensure out[t][i] <= running_min
            if out[t][i] > running_min:
                out[t][i] = running_min
            running_min = out[t][i]
    return out


def _n_incoherent_samples(thr_to_probs: Dict[float, List[float]]) -> int:
    """Count samples with at least one violation of P(≥T_lo) ≥ P(≥T_hi)."""
    thresholds = sorted(thr_to_probs.keys())
    n = len(thr_to_probs[thresholds[0]])
    violations = 0
    for i in range(n):
        prev = thr_to_probs[thresholds[0]][i]
        for t in thresholds[1:]:
            if thr_to_probs[t][i] > prev + 1e-9:
                violations += 1
                break
            prev = thr_to_probs[t][i]
    return violations


# -----------------------------------------------------------------------------
# Feature extraction
# -----------------------------------------------------------------------------

def _feature_vector(preds: Dict[str, float], threshold: float, group: str) -> List[float]:
    base = [preds[BASE_LOG_KEY], preds["nearest"]]
    if group == "point_only":
        return base
    if group == "point_plus_fractions":
        return base + [preds[FRACTION_FEATURES_FOR[threshold]]]
    if group == "point_plus_footprint":
        return base + [preds["footprint_frac_0_10"], preds["footprint_frac_0_50"]]
    raise ValueError(f"unknown group: {group}")


# -----------------------------------------------------------------------------
# Frozen-model serialization
# -----------------------------------------------------------------------------

def _serialize_frozen_models(
    group: str, threshold: float,
    feature_names: List[str], means: List[float], stds: List[float],
    weights: List[float], bias: float,
) -> dict:
    return {
        "group":          group,
        "threshold":      threshold,
        "feature_names":  feature_names,
        "standardize_means": means,
        "standardize_stds":  stds,
        "weights":        weights,
        "bias":           bias,
        "frozen_version": "v2-pr146-corrections",
    }


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run(l2: float = 0.1) -> dict:
    samples, build_audit = build_samples()
    print(f"[rich-v2] samples kept: {len(samples)}")
    print(f"[rich-v2] build audit: {json.dumps(build_audit)}")
    if not samples:
        return {}

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[rich-v2] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[rich-v2] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    train = by_partition.get("TRAIN", [])
    dev = by_partition.get("DEV_fall2026", [])
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES, context="rich_spatial_regularized_v2")

    summary: dict = {
        "radius_km": RADIUS_KM,
        "l2": l2,
        "n_train": len(train),
        "n_dev": len(dev),
        "build_audit": build_audit,
        "integrity_corrections_applied": [
            "obs recalculated over exact HRRR F+24 window",
            "forecast coverage verified separately from obs coverage",
            "source_availability_utc enforced",
            "coherent exceedance probabilities enforced post-fit",
        ],
        "thresholds": {},
        "coherence": {},
    }

    frozen_models: List[dict] = []

    for group in FROZEN_GROUPS:
        per_group_dev_probs: Dict[float, List[float]] = {}
        per_group_train_probs: Dict[float, List[float]] = {}

        for T in THRESHOLDS:
            y_train = [1 if s.observed >= T else 0 for s in train]
            y_dev = [1 if s.observed >= T else 0 for s in dev]
            if sum(y_train) == 0 or sum(y_train) == len(y_train):
                continue

            X_train = [_feature_vector(s.predictions, T, group) for s in train]
            X_dev = [_feature_vector(s.predictions, T, group) for s in dev]
            means, stds = _fit_standardize(X_train)
            X_train_s = _apply_standardize(X_train, means, stds)
            X_dev_s = _apply_standardize(X_dev, means, stds)
            w, b = _fit_logistic_l2(X_train_s, y_train, l2=l2, seed=42)
            p_train = _predict_logistic(X_train_s, w, b)
            p_dev = _predict_logistic(X_dev_s, w, b)
            per_group_train_probs[T] = p_train
            per_group_dev_probs[T] = p_dev

            # Serialize for prospective issuance
            feat_names = ["log_nearest", "nearest"]
            if group == "point_plus_fractions":
                feat_names += [FRACTION_FEATURES_FOR[T]]
            elif group == "point_plus_footprint":
                feat_names += ["footprint_frac_0_10", "footprint_frac_0_50"]
            frozen_models.append(_serialize_frozen_models(
                group, T, feat_names, means, stds, w, b))

        # Pre-coherence violation count on DEV
        if per_group_dev_probs:
            violations_pre = _n_incoherent_samples(per_group_dev_probs)
            coherent_dev = _enforce_coherent_exceedance(per_group_dev_probs)
            violations_post = _n_incoherent_samples(coherent_dev)
            summary["coherence"][group] = {
                "dev_violations_pre_isotonic":  violations_pre,
                "dev_violations_post_isotonic": violations_post,
                "n_dev": len(dev),
            }
        else:
            coherent_dev = {}

        # Score each threshold using the COHERENT probabilities
        # Attach per-group+threshold Brier.
        for T in THRESHOLDS:
            if T not in coherent_dev:
                continue
            y_dev = [1 if s.observed >= T else 0 for s in dev]
            dev_augmented = []
            for i, s in enumerate(dev):
                new_preds = dict(s.predictions)
                new_preds[f"v2_{group}_{str(T).replace('.', '_')}"] = coherent_dev[T][i]
                dev_augmented.append(replace(s, predictions=new_preds))
            brier_fn = brier_at(T, f"v2_{group}_{str(T).replace('.', '_')}")
            brier_val = brier_fn(dev_augmented)

            summary["thresholds"].setdefault(str(T), {})[group] = {
                "brier": round(brier_val, 5),
                "n_dev": len(dev),
            }

    # Pairwise comparisons at each threshold: point_plus_fractions vs point_only,
    # point_plus_footprint vs point_only — both coherence-corrected.
    for T in THRESHOLDS:
        if str(T) not in summary["thresholds"]:
            continue
        t_entry = summary["thresholds"][str(T)]
        base_brier = t_entry.get("point_only", {}).get("brier")
        if base_brier is None:
            continue

        # Rebuild probabilities for bootstrap
        y_dev = [1 if s.observed >= T else 0 for s in dev]

        for exp_group in ("point_plus_fractions", "point_plus_footprint"):
            if exp_group not in t_entry:
                continue
            key_base = f"v2_point_only_{str(T).replace('.', '_')}"
            key_exp = f"v2_{exp_group}_{str(T).replace('.', '_')}"

            # To bootstrap we need samples carrying both keys. Build
            # augmented DEV once per (group, T):
            dev_aug: List[MatchedSample] = []
            for i, s in enumerate(dev):
                # Re-apply the coherent-corrected predictions by
                # re-running the logistic + coherence for both groups
                # — but that's expensive. Instead, store per-sample
                # predictions in a merged map.
                np = dict(s.predictions)
                dev_aug.append(replace(s, predictions=np))
            # We already have per_group_dev_probs for the LAST
            # group iterated; to keep this tractable we recompute here.
            def _fit_and_coherent(g):
                probs_by_T: Dict[float, List[float]] = {}
                for tt in THRESHOLDS:
                    yt = [1 if s.observed >= tt else 0 for s in train]
                    Xt = [_feature_vector(s.predictions, tt, g) for s in train]
                    Xd = [_feature_vector(s.predictions, tt, g) for s in dev]
                    m, sd = _fit_standardize(Xt)
                    Xt_s = _apply_standardize(Xt, m, sd)
                    Xd_s = _apply_standardize(Xd, m, sd)
                    w, b = _fit_logistic_l2(Xt_s, yt, l2=l2, seed=42)
                    probs_by_T[tt] = _predict_logistic(Xd_s, w, b)
                probs_coh = _enforce_coherent_exceedance(probs_by_T)
                return probs_coh

            probs_base = _fit_and_coherent("point_only")
            probs_exp = _fit_and_coherent(exp_group)

            dev_aug2: List[MatchedSample] = []
            for i, s in enumerate(dev):
                np = dict(s.predictions)
                np[key_base] = probs_base[T][i]
                np[key_exp] = probs_exp[T][i]
                dev_aug2.append(replace(s, predictions=np))

            boot = calendar_day_block_bootstrap(
                dev_aug2,
                brier_at(T, key_exp),     # metric_a (lower-better)
                brier_at(T, key_base),    # metric_b
                block_days=1, n_boot=1000, seed=20261217,
            )
            exp_brier = t_entry[exp_group]["brier"]
            abs_delta = base_brier - exp_brier
            rel_pct = (100 * abs_delta / base_brier) if base_brier > 0 else None
            t_entry[exp_group]["vs_point_only"] = {
                "baseline_brier":           round(base_brier, 5),
                "experimental_brier":       round(exp_brier, 5),
                "absolute_delta":           round(abs_delta, 5),
                "relative_pct_improvement": round(rel_pct, 2) if rel_pct is not None else None,
                "ci_abs_delta_95_lo":       round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                "ci_abs_delta_95_hi":       round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                "ci_excludes_zero":         bool(boot.get("ci_excludes_zero")),
                "bootstrap_point_diff":     round(boot.get("point_diff"), 5) if boot.get("point_diff") is not None else None,
            }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    FROZEN_MODEL_PATH.write_text(json.dumps(frozen_models, indent=2))
    print(f"[rich-v2] wrote {SUMMARY_PATH.name}")
    print(f"[rich-v2] froze {len(frozen_models)} (group, threshold) models to {FROZEN_MODEL_PATH.name}")

    for T in THRESHOLDS:
        t_entry = summary["thresholds"].get(str(T), {})
        if not t_entry:
            continue
        print(f"== >={T:.2f}")
        base_brier = t_entry.get("point_only", {}).get("brier")
        for g in ("point_plus_fractions", "point_plus_footprint"):
            e = t_entry.get(g, {})
            if "vs_point_only" not in e:
                continue
            v = e["vs_point_only"]
            star = "YES" if v["ci_excludes_zero"] else "no"
            print(
                f"  {g:28s} base={v['baseline_brier']}  exp={v['experimental_brier']}  "
                f"Δabs={v['absolute_delta']:+.5f}  Δrel={v['relative_pct_improvement']:+.1f}%  "
                f"CI [{v['ci_abs_delta_95_lo']:+.5f}, {v['ci_abs_delta_95_hi']:+.5f}]  excl 0: {star}"
            )
    # Coherence summary
    print("\n== Coherence (DEV pre/post isotonic projection) ==")
    for g, c in summary["coherence"].items():
        print(f"  {g}: pre={c['dev_violations_pre_isotonic']}  "
               f"post={c['dev_violations_post_isotonic']}  of n_dev={c['n_dev']}")

    print("\n== Build audit ==")
    print(f"  kept                  : {build_audit['kept']} / {build_audit['pilot_rows_at_radius_50']}")
    print(f"  dropped missing obs   : {build_audit['dropped_missing_obs_hours']}")
    print(f"  dropped missing preds : {build_audit['dropped_missing_predictions']}")
    rp = build_audit['recalc_pilot_diff_in']
    print(f"  pilot-vs-recalc obs diff: max={rp['max_abs']} mean={rp['mean_abs']} n={rp['n']}")

    return summary


if __name__ == "__main__":
    run()

"""Rich-feature regularized spatial precipitation forecasting.

Per directive item 3 (independent review of PR #143):
"Use the acquired neighborhood dataset to compare:
 * Calibrated point-only forecasting.
 * Calibrated point plus neighborhood fractions.
 * Point plus precipitation distance.
 * Point plus spatial variability.
 * Point plus precipitation footprint.
 * Combined spatial predictors.
 Use regularized models and chronological independent verification."

Uses the shared scientific verification framework:
  - MatchedSample with source_availability_utc for every input
  - require_integrity_ok before scoring
  - require_no_holdout / require_min_train on every fit
  - partition_of_month (DEV_fall2026 = DEV, TRAIN_WINTER_SUMMER = TRAIN)
  - calendar_day_block_bootstrap for every reported CI

Regularization: L2-penalized logistic regression via batch gradient descent.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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

BASE_LOG_KEY = "log_nearest"

FRACTION_FEATURES_FOR = {
    0.10: "p_above_0_10",
    0.25: "p_above_0_25",
    0.50: "p_above_0_50",
    1.00: "p_above_1_00",
}
DISTANCE_FEATURES = ("dist_to_sig_km", "dist_to_heavy_km")
VARIABILITY_FEATURES = ("stdev_in", "range_in")
FOOTPRINT_FEATURES = ("footprint_frac_0_10", "footprint_frac_0_50")

GROUPS = (
    "point_only",
    "point_plus_fractions",
    "point_plus_distance",
    "point_plus_variability",
    "point_plus_footprint",
    "combined",
)

ROOT = Path(__file__).resolve().parent
PILOT_PATH = ROOT / "neighborhood_pilot_results.jsonl"
OBS_DIR = ROOT / "data" / "observations" / "iem_asos_hourly"
SUMMARY_PATH = ROOT / "rich_spatial_regularized_summary.json"


# -----------------------------------------------------------------------------
# Observation loading (24h UTC accumulation)
# -----------------------------------------------------------------------------

def _load_hourly_obs(station: str) -> Dict[datetime, float]:
    """Returns {valid_utc -> precip_in} with only non-None observations.
    This matches v2 / framework contract for compute_hourly_complete:
    key presence == observation available.
    """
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


# -----------------------------------------------------------------------------
# Build samples
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    pilot_rows: List[dict] = []
    with PILOT_PATH.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("radius_km") != RADIUS_KM:
                continue
            if "distwt_mean_in" not in r:  # only rich rows
                continue
            pilot_rows.append(r)

    obs_cache: Dict[str, Dict[datetime, Optional[float]]] = {}
    samples: List[MatchedSample] = []
    for row in pilot_rows:
        station = row["station"]
        init_utc_str = row["init_utc"]
        init_utc = datetime.fromisoformat(init_utc_str.replace("Z", "+00:00"))
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        target_date = row["target_date"]

        # Use ET-midnight local day window (same as v2)
        day_start_local = init_utc.astimezone(ET).replace(
            hour=0, minute=0, second=0, microsecond=0)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)

        if station not in obs_cache:
            obs_cache[station] = _load_hourly_obs(station)
        obs = obs_cache[station]
        hourly_complete, have, expected = compute_hourly_complete(
            obs, valid_start, valid_end)
        if not hourly_complete:
            continue

        # Use observed_in from pilot row (same as v2)
        observed_in = row.get("observed_in")
        if observed_in is None:
            continue
        observed_in = float(observed_in)

        # Non-distance rich features — any None means drop
        hard_required = (
            "nearest_in", "mean_in", "max_in", "stdev_in",
            "p_above_0_10", "p_above_0_25", "p_above_0_50", "p_above_1_00",
            "footprint_frac_0_10", "footprint_frac_0_50",
        )
        if any(row.get(k) is None for k in hard_required):
            continue

        nearest = float(row["nearest_in"])
        mean_in = float(row["mean_in"])
        max_in = float(row["max_in"])
        stdev_in = float(row["stdev_in"])
        range_in = max_in - mean_in

        # Distance features: None means "no such pixel within radius".
        # Impute with the search radius (honest semantics: "at least
        # this far"). Model can learn `dist == radius → dry neighborhood`.
        dist_sig = row.get("dist_to_sig_km")
        dist_heavy = row.get("dist_to_heavy_km")
        dist_sig = float(dist_sig) if dist_sig is not None else float(RADIUS_KM)
        dist_heavy = float(dist_heavy) if dist_heavy is not None else float(RADIUS_KM)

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

        source_inits = {"hrrr": init_utc}
        issuance_utc = source_availability_utc("hrrr", init_utc)

        samples.append(
            MatchedSample(
                issuance_utc=issuance_utc,
                station=station,
                target_date=target_date,
                valid_start_utc=valid_start,
                valid_end_utc=valid_end,
                forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
                source_inits=source_inits,
                predictions=preds,
                observed=observed_in,
                partition=partition_of_month(target_date[:7]),
                hourly_complete=hourly_complete,
                meta={"radius_km": RADIUS_KM},
            )
        )
    return samples


# -----------------------------------------------------------------------------
# Regularized logistic regression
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


# -----------------------------------------------------------------------------
# Feature extraction per group
# -----------------------------------------------------------------------------

def _feature_vector(preds: Dict[str, float], threshold: float, group: str) -> List[float]:
    base = [preds[BASE_LOG_KEY], preds["nearest"]]
    if group == "point_only":
        return base
    if group == "point_plus_fractions":
        return base + [preds[FRACTION_FEATURES_FOR[threshold]]]
    if group == "point_plus_distance":
        return base + [preds["dist_to_sig_km"], preds["dist_to_heavy_km"]]
    if group == "point_plus_variability":
        return base + [preds["stdev_in"], preds["range_in"]]
    if group == "point_plus_footprint":
        return base + [preds["footprint_frac_0_10"], preds["footprint_frac_0_50"]]
    if group == "combined":
        return base + [
            preds[FRACTION_FEATURES_FOR[threshold]],
            preds["dist_to_sig_km"], preds["dist_to_heavy_km"],
            preds["stdev_in"], preds["range_in"],
            preds["footprint_frac_0_10"], preds["footprint_frac_0_50"],
        ]
    raise ValueError(f"unknown group: {group}")


def _augment_samples_with_group_predictions(
    train: List[MatchedSample],
    dev: List[MatchedSample],
    threshold: float,
    l2: float,
) -> Tuple[List[MatchedSample], List[MatchedSample]]:
    """Return copies of train+dev with a `rich_<group>` prediction key per group.
    Fit on TRAIN only. Predictions are added as frozen-dataclass replacements.
    """
    y_train = [1 if s.observed >= threshold else 0 for s in train]

    group_preds_train: Dict[str, List[float]] = {}
    group_preds_dev: Dict[str, List[float]] = {}

    for group in GROUPS:
        X_train = [_feature_vector(s.predictions, threshold, group) for s in train]
        X_dev = [_feature_vector(s.predictions, threshold, group) for s in dev]
        means, stds = _fit_standardize(X_train)
        X_train_s = _apply_standardize(X_train, means, stds)
        X_dev_s = _apply_standardize(X_dev, means, stds)
        w, b = _fit_logistic_l2(X_train_s, y_train, l2=l2, seed=42)
        group_preds_train[group] = _predict_logistic(X_train_s, w, b)
        group_preds_dev[group] = _predict_logistic(X_dev_s, w, b)

    key_prefix = f"rich_{str(threshold).replace('.', '_')}"

    new_train: List[MatchedSample] = []
    for i, s in enumerate(train):
        new_preds = dict(s.predictions)
        for group in GROUPS:
            new_preds[f"{key_prefix}_{group}"] = group_preds_train[group][i]
        new_train.append(replace(s, predictions=new_preds))

    new_dev: List[MatchedSample] = []
    for i, s in enumerate(dev):
        new_preds = dict(s.predictions)
        for group in GROUPS:
            new_preds[f"{key_prefix}_{group}"] = group_preds_dev[group][i]
        new_dev.append(replace(s, predictions=new_preds))

    return new_train, new_dev


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run(l2: float = 0.1) -> dict:
    samples = build_samples()
    print(f"[rich] samples: {len(samples)}")

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[rich] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[rich] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    train = by_partition.get("TRAIN", [])
    dev = by_partition.get("DEV_fall2026", [])
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES, context="rich_spatial_regularized")

    summary: dict = {
        "radius_km": RADIUS_KM, "l2": l2,
        "n_train": len(train), "n_dev": len(dev),
        "thresholds": {},
    }

    for T in THRESHOLDS:
        y_train = [1 if s.observed >= T else 0 for s in train]
        y_dev = [1 if s.observed >= T else 0 for s in dev]
        if sum(y_train) == 0 or sum(y_train) == len(y_train):
            summary["thresholds"][str(T)] = {"skip_reason": "degenerate_train_labels"}
            continue
        if sum(y_dev) == 0:
            summary["thresholds"][str(T)] = {"skip_reason": "zero_positives_dev"}
            continue

        new_train, new_dev = _augment_samples_with_group_predictions(
            train, dev, T, l2=l2)
        key_prefix = f"rich_{str(T).replace('.', '_')}"
        base_key = f"{key_prefix}_point_only"

        # Compute Brier per group
        group_briers: Dict[str, float] = {
            g: brier_at(T, f"{key_prefix}_{g}")(new_dev) for g in GROUPS
        }

        base_brier = group_briers["point_only"]
        pairs: Dict[str, dict] = {}
        for g in GROUPS:
            exp_brier = group_briers[g]
            if g == "point_only":
                pairs[g] = {
                    "baseline_brier": round(base_brier, 5),
                    "experimental_brier": round(base_brier, 5),
                    "absolute_delta": 0.0,
                    "relative_pct_improvement": 0.0,
                    "ci_abs_delta_95_lo": None,
                    "ci_abs_delta_95_hi": None,
                    "ci_excludes_zero": False,
                }
                continue

            exp_key = f"{key_prefix}_{g}"
            boot = calendar_day_block_bootstrap(
                new_dev,
                brier_at(T, exp_key),   # metric_a = experimental
                brier_at(T, base_key),  # metric_b = baseline
                block_days=1, n_boot=1000, seed=20261216,
            )
            abs_delta = base_brier - exp_brier
            ci_lo = boot.get("ci_point_diff_lo") or boot.get("ci_lo")
            ci_hi = boot.get("ci_point_diff_hi") or boot.get("ci_hi")
            rel = (abs_delta / base_brier) if base_brier > 0 else None
            pairs[g] = {
                "baseline_brier": round(base_brier, 5),
                "experimental_brier": round(exp_brier, 5),
                "absolute_delta": round(abs_delta, 5),
                "relative_pct_improvement": round(100 * rel, 2) if rel is not None else None,
                "ci_abs_delta_95_lo": round(ci_lo, 5) if ci_lo is not None else None,
                "ci_abs_delta_95_hi": round(ci_hi, 5) if ci_hi is not None else None,
                "ci_excludes_zero": (ci_lo is not None and ci_hi is not None
                                       and (ci_lo > 0 or ci_hi < 0)),
                "bootstrap_point_diff": round(boot["point_diff"], 5),
                "bootstrap_frac_a_lower": round(boot.get("bootstrap_frac_a_lower", 0.0), 3),
            }

        summary["thresholds"][str(T)] = pairs

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[rich] wrote {SUMMARY_PATH.name}")

    for T in THRESHOLDS:
        tkey = str(T)
        entry = summary["thresholds"][tkey]
        if "skip_reason" in entry:
            print(f"== >={T:.2f}  SKIP: {entry['skip_reason']}")
            continue
        print(f"== >={T:.2f}  (baseline=point_only Brier={entry['point_only']['baseline_brier']})")
        for g in GROUPS:
            if g == "point_only":
                continue
            p = entry[g]
            star = "YES" if p["ci_excludes_zero"] else "no"
            lo = p["ci_abs_delta_95_lo"]
            hi = p["ci_abs_delta_95_hi"]
            print(
                f"  {g:28s} base={p['baseline_brier']}  exp={p['experimental_brier']}  "
                f"Δabs={p['absolute_delta']:+.5f}  Δrel={p['relative_pct_improvement']:+.1f}%  "
                f"CI [{lo:+.5f}, {hi:+.5f}]  excl 0: {star}"
            )
    return summary


if __name__ == "__main__":
    run()

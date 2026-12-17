"""Two-stage precipitation framework-port (directive #8).

Framework-enforced occurrence + conditional-accumulation calibration.

Stage 1 (OCCURRENCE): P(precip ≥ 0.01") — logistic regression on
  [log(ens_mean + ε), sqrt(ens_spread)]

Stage 2 (CONDITIONAL AMOUNT): E[log(precip+ε) | wet] — linear regression
  on the same features, fit on TRAIN wet rows only. Predicted precip =
  exp(fit) - ε.

Point forecast for Brier / accumulation: amount = P(wet) · E[amt|wet]
P(≥T) from two-stage = P(wet) · P(log(amt)+N > log(T) | fit variance)
(uses Gaussian conditional distribution of log-amount around its mean).

Framework guards: MatchedSample + require_integrity_ok +
require_min_train + calendar_day_block_bootstrap.

Comparisons on identical DEV/VAL samples:
  - raw GEFS mean (deterministic amount)
  - raw GEFS P(≥T) (ensemble frequency)
  - CSG v2 P(≥T) (PR #154, same feature set)
  - two_stage P(≥T) (this module)

Metric: Brier for P(≥T) at thresholds 0.10/0.25/0.50/1.00; MAE on
compound amount; bootstrap CI vs raw-ens.
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.csg_emos_v2 import (
    _available_gefs_members,
    _gefs_member_24h_totals_per_station_date,
    _load_iem_hourly_by_date,
)
from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample,
    brier_at,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    source_availability_utc,
)

ET = ZoneInfo("America/New_York")
EPS = 1e-3
WET_THRESHOLD = 0.01
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
MIN_TRAIN_SAMPLES = 50
MIN_WET_TRAIN_SAMPLES = 20

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "two_stage_framework_summary.json"


# -----------------------------------------------------------------------------
# Sample building (reuses csg_emos_v2 utilities)
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    members = _available_gefs_members()
    if len(members) < 5:
        return []
    per_member: Dict[str, Dict[Tuple[str, str], Tuple[float, datetime]]] = {}
    for m in members:
        per_member[m] = _gefs_member_24h_totals_per_station_date(m)

    common_sd = set(per_member[members[0]].keys())
    for m in members[1:]:
        common_sd &= set(per_member[m].keys())

    station_obs: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for sid in sorted(set(sd[0] for sd in common_sd)):
        station_obs[sid] = _load_iem_hourly_by_date(sid)

    samples: List[MatchedSample] = []
    for (station, target_date) in sorted(common_sd):
        obs_hourly = station_obs.get(station, {}).get(target_date)
        if obs_hourly is None:
            continue
        if any(v is None for v in obs_hourly):
            continue
        observed_total = sum(v for v in obs_hourly if v is not None)

        totals = [per_member[m][(station, target_date)][0] for m in members]
        ens_mean = mean(totals)
        ens_std = stdev(totals) if len(totals) >= 2 else 0.0

        latest_init = max(per_member[m][(station, target_date)][1] for m in members)
        issuance_utc = source_availability_utc("gefs_ensemble", latest_init)

        y, mo, d = (int(x) for x in target_date.split("-"))
        day_start_local = datetime(y, mo, d, 0, 0, tzinfo=ET)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)

        samples.append(MatchedSample(
            issuance_utc=issuance_utc,
            station=station,
            target_date=target_date,
            valid_start_utc=valid_start,
            valid_end_utc=valid_end,
            forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
            source_inits={"gefs_ensemble": latest_init},
            predictions={
                "ens_mean":           ens_mean,
                "log_ens_mean":       math.log(ens_mean + EPS),
                "sqrt_ens_spread":    math.sqrt(max(0.0, ens_std) + EPS),
                "ens_frac_above_0_1": sum(1 for v in totals if v >= 0.10) / len(totals),
                "ens_frac_above_0_25": sum(1 for v in totals if v >= 0.25) / len(totals),
                "ens_frac_above_0_5": sum(1 for v in totals if v >= 0.50) / len(totals),
                "ens_frac_above_1_0": sum(1 for v in totals if v >= 1.00) / len(totals),
            },
            observed=float(observed_total),
            partition=partition_of_month(target_date[:7]),
            hourly_complete=True,
            meta={
                "n_members": len(members),
                "member_totals_in": [round(t, 4) for t in totals],
            },
        ))
    return samples


# -----------------------------------------------------------------------------
# Logistic regression
# -----------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _fit_logistic_l2(X: List[List[float]], y: List[int],
                       lr: float = 0.1, epochs: int = 500, l2: float = 0.1,
                       seed: int = 20261217,
                       ) -> Tuple[List[float], float]:
    if len(X) < MIN_TRAIN_SAMPLES:
        raise RuntimeError(f"fit_logistic requires n>={MIN_TRAIN_SAMPLES}")
    k = len(X[0])
    n = len(X)
    rng = random.Random(seed)
    w = [rng.uniform(-0.01, 0.01) for _ in range(k)]
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * k
        gb = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(k))
            p = _sigmoid(z)
            err = p - y[i]
            gb += err
            for j in range(k):
                gw[j] += err * X[i][j]
        for j in range(k):
            gw[j] = gw[j] / n + l2 * w[j]
            w[j] -= lr * gw[j]
        b -= lr * (gb / n)
    return w, b


def _fit_linear_l2(X: List[List[float]], y: List[float],
                     l2: float = 0.1,
                     ) -> Tuple[List[float], float, float]:
    """Fit y ≈ b + w·x via ridge (closed-form with manual numerics).
    Returns (w, b, residual_std)."""
    n = len(X)
    if n == 0:
        raise ValueError("empty training")
    k = len(X[0])
    # Center features
    means_x = [sum(row[j] for row in X) / n for j in range(k)]
    centered = [[row[j] - means_x[j] for j in range(k)] for row in X]
    mean_y = sum(y) / n
    # XtX + l2·I
    xtx = [[sum(centered[i][p] * centered[i][q] for i in range(n))
             for q in range(k)]
            for p in range(k)]
    for p in range(k):
        xtx[p][p] += l2
    xty = [sum(centered[i][p] * (y[i] - mean_y) for i in range(n))
            for p in range(k)]
    # Solve xtx · w = xty via Gaussian elimination
    aug = [row[:] + [xty[p]] for p, row in enumerate(xtx)]
    for p in range(k):
        # Pivot
        max_r = p
        for r in range(p + 1, k):
            if abs(aug[r][p]) > abs(aug[max_r][p]):
                max_r = r
        aug[p], aug[max_r] = aug[max_r], aug[p]
        pivot = aug[p][p]
        if abs(pivot) < 1e-12:
            pivot = 1e-12
        for q in range(p, k + 1):
            aug[p][q] /= pivot
        for r in range(k):
            if r == p:
                continue
            factor = aug[r][p]
            for q in range(p, k + 1):
                aug[r][q] -= factor * aug[p][q]
    w = [aug[p][k] for p in range(k)]
    b = mean_y - sum(w[j] * means_x[j] for j in range(k))
    # Residual std
    residuals = []
    for i in range(n):
        pred = b + sum(w[j] * X[i][j] for j in range(k))
        residuals.append(y[i] - pred)
    if len(residuals) <= 1:
        res_std = 0.0
    else:
        mu = sum(residuals) / len(residuals)
        res_std = math.sqrt(sum((r - mu) ** 2 for r in residuals) / len(residuals))
    return w, b, res_std


def _normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# -----------------------------------------------------------------------------
# Two-stage fit + predict
# -----------------------------------------------------------------------------

STAGE_FEATURES = ("log_ens_mean", "sqrt_ens_spread")


def _feature_vector(preds: Dict[str, float]) -> List[float]:
    return [preds[k] for k in STAGE_FEATURES]


def fit_two_stage(train: List[MatchedSample]) -> dict:
    """Fit Stage 1 (occurrence) and Stage 2 (log-amount on wet)."""
    X = [_feature_vector(s.predictions) for s in train]
    y_occ = [1 if s.observed >= WET_THRESHOLD else 0 for s in train]
    if sum(y_occ) == 0:
        raise RuntimeError("no wet samples in train")

    w1, b1 = _fit_logistic_l2(X, y_occ)

    wet_train = [s for s in train if s.observed >= WET_THRESHOLD]
    if len(wet_train) < MIN_WET_TRAIN_SAMPLES:
        raise RuntimeError(f"fit_two_stage requires ≥{MIN_WET_TRAIN_SAMPLES} wet samples; "
                             f"got {len(wet_train)}")
    X_wet = [_feature_vector(s.predictions) for s in wet_train]
    y_amt = [math.log(s.observed + EPS) for s in wet_train]
    w2, b2, res_std = _fit_linear_l2(X_wet, y_amt)
    return {
        "stage1_w": w1, "stage1_b": b1,
        "stage2_w": w2, "stage2_b": b2, "stage2_res_std": res_std,
        "n_train": len(train), "n_wet_train": len(wet_train),
    }


def apply_two_stage(preds: Dict[str, float], coefs: dict) -> dict:
    """Return {p_wet, mean_log_amt, p_exceed[T]} for each threshold T."""
    x = _feature_vector(preds)
    z1 = coefs["stage1_b"] + sum(coefs["stage1_w"][j] * x[j] for j in range(len(x)))
    p_wet = _sigmoid(z1)
    z2 = coefs["stage2_b"] + sum(coefs["stage2_w"][j] * x[j] for j in range(len(x)))
    mean_log_amt = z2
    exp_amt = max(0.0, math.exp(mean_log_amt) - EPS)
    # P(≥T) = P(wet) · P(amt ≥ T | wet)
    # P(amt ≥ T | wet) = P(log(amt+eps) ≥ log(T+eps)) = Φ((mean_log - log(T+eps)) / σ)
    out = {"p_wet": p_wet, "exp_amt": p_wet * exp_amt,
            "mean_log_amt": mean_log_amt}
    for T in THRESHOLDS:
        log_T = math.log(T + EPS)
        sigma = max(0.1, coefs["stage2_res_std"])
        z = (mean_log_amt - log_T) / sigma
        p_amt_ge_T = 1.0 - _normal_cdf(-z)  # = Φ(z)
        out[f"p_exceed_{str(T).replace('.', '_')}"] = p_wet * p_amt_ge_T
    return out


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def _add_predictions(samples: List[MatchedSample], coefs: dict) -> List[MatchedSample]:
    out = []
    for s in samples:
        r = apply_two_stage(s.predictions, coefs)
        new_preds = dict(s.predictions)
        new_preds["ts_p_wet"] = r["p_wet"]
        new_preds["ts_exp_amt"] = r["exp_amt"]
        for T in THRESHOLDS:
            tk = str(T).replace(".", "_")
            new_preds[f"ts_p_exceed_{tk}"] = r[f"p_exceed_{tk}"]
            # raw ensemble P(≥T) for comparison
            new_preds[f"raw_ens_p_exceed_{tk}"] = s.predictions.get(
                f"ens_frac_above_{tk}", 0.0)
        out.append(replace(s, predictions=new_preds))
    return out


def _brier_variant(variant: str, T: float
                    ) -> Callable[[List[MatchedSample]], float]:
    key = f"{variant}_p_exceed_{str(T).replace('.', '_')}"
    def _fn(subs):
        pairs = []
        for s in subs:
            p = s.predictions.get(key)
            if p is None:
                continue
            pairs.append((p, 1.0 if s.observed >= T else 0.0))
        if not pairs:
            raise ValueError("no pairs")
        return mean((p - o) ** 2 for p, o in pairs)
    return _fn


def run() -> dict:
    samples = build_samples()
    print(f"[two-stage] samples: {len(samples)}")
    if len(samples) < MIN_TRAIN_SAMPLES * 2:
        print(f"[two-stage] too few samples; aborting")
        return {}

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[two-stage] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[two-stage] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    train = by_partition.get("TRAIN", [])
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES, context="two_stage_framework")

    try:
        coefs = fit_two_stage(train)
    except RuntimeError as e:
        print(f"[two-stage] fit failed: {e}")
        return {"fit_error": str(e)}
    print(f"[two-stage] stage1 w={coefs['stage1_w']} b={coefs['stage1_b']:.3f}")
    print(f"[two-stage] stage2 w={coefs['stage2_w']} b={coefs['stage2_b']:.3f}  res_std={coefs['stage2_res_std']:.3f}")
    print(f"[two-stage] n_train={coefs['n_train']}  n_wet_train={coefs['n_wet_train']}")

    samples_pred = _add_predictions(samples, coefs)

    summary: dict = {
        "n_samples_total": len(samples_pred),
        "features":        list(STAGE_FEATURES),
        "coefs":           {k: (list(v) if isinstance(v, (list, tuple)) else v)
                              for k, v in coefs.items() if k != "stage1_w" and k != "stage2_w"},
        "stage1_w":        coefs["stage1_w"],
        "stage2_w":        coefs["stage2_w"],
        "thresholds":      {},
    }

    for T in THRESHOLDS:
        tkey = str(T)
        summary["thresholds"][tkey] = {"by_partition": {}}
        for part in ("DEV_fall2026", "VAL", "TRAIN"):
            subs = [s for s in samples_pred if s.partition == part]
            if not subs:
                continue
            brier_ts = _brier_variant("ts", T)(subs)
            brier_raw = _brier_variant("raw_ens", T)(subs)
            boot = calendar_day_block_bootstrap(
                subs, _brier_variant("ts", T),
                _brier_variant("raw_ens", T),
                block_days=1, n_boot=1000, seed=20261217,
            )
            abs_delta = brier_raw - brier_ts
            rel = (100 * abs_delta / brier_raw) if brier_raw > 0 else None
            summary["thresholds"][tkey]["by_partition"][part] = {
                "n":                        len(subs),
                "brier_raw_ens":            round(brier_raw, 5),
                "brier_two_stage":          round(brier_ts, 5),
                "absolute_delta":           round(abs_delta, 5),
                "relative_pct_improvement": round(rel, 2) if rel is not None else None,
                "ci_lo":                    round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                "ci_hi":                    round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                "ci_excludes_zero":         bool(boot.get("ci_excludes_zero")),
            }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[two-stage] wrote {SUMMARY_PATH.name}")

    for tkey, entry in summary["thresholds"].items():
        print(f"\n== >={tkey}")
        for part, s in entry["by_partition"].items():
            star = "YES" if s["ci_excludes_zero"] else "no"
            print(f"  {part:>14s} n={s['n']}  raw_ens Brier={s['brier_raw_ens']}  "
                   f"ts Brier={s['brier_two_stage']}  Δrel={s['relative_pct_improvement']:+.1f}%  "
                   f"excl 0: {star}")

    return summary


if __name__ == "__main__":
    run()

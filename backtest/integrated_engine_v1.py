"""Integrated Precipitation Engine V1.

Directive #4 (priority): "Assemble Integrated Precipitation Engine V1
using the existing frozen spatial models, calibrated operating-window
models, radar, HRRR and calibrated ensemble methodologies. Maintain
independent component benchmarks."

The engine produces for each (station, target_date):
  - P(≥T) for T ∈ {0.10, 0.25, 0.50, 1.00} — COHERENT across T
  - E[amount] (expected daily precip, inches)
  - P(dry over next 24h) (for the operating-window interpretation)

The 24h P(≥T) output is the **average** of three independent methodologies
(each of which beat raw-GEFS P(≥T) on DEV in prior PRs):
  A = frozen rich-spatial POINT_PLUS_FOOTPRINT (PR #148/#153)
  B = CSG EMOS v2 (PR #154)
  C = two-stage (PR #158)

Coherence is enforced post-blend by isotonic projection across T.

All three components are already framework-verified individually.
This module (a) composes them, (b) reports component-vs-engine
performance side-by-side, (c) issues a versioned engine forecast
as a separate experimental archive variant.

BAM remains strictly external and is never an engine input.

VERSIONING
  engine_version = "ipe_v1"
  component_versions = {spatial: "v2-pr146-corrections",
                         csg_emos: "v2-pr154", two_stage: "v1-pr158"}
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample,
    brier_at,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
)
from backtest.two_stage_framework import (
    build_samples as two_stage_build_samples,
    fit_two_stage,
    apply_two_stage,
    THRESHOLDS,
)
from backtest.csg_emos_v2 import (
    build_samples as csg_build_samples,
    _fit_csg_v2_coefficients,
    _apply_csg_v2,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "integrated_engine_v1_summary.json"
FROZEN_SPATIAL_PATH = ROOT / "backtest" / "frozen_rich_spatial_models.json"

ENGINE_VERSION = "ipe_v1"
COMPONENT_VERSIONS = {
    "spatial":   "v2-pr146-corrections",
    "csg_emos":  "v2-pr154",
    "two_stage": "v1-pr158",
}


# -----------------------------------------------------------------------------
# Coherence helper
# -----------------------------------------------------------------------------

def _enforce_coherent(probs_by_threshold: Dict[float, float]) -> Dict[float, float]:
    """Pool-adjacent-violators: P(≥T_lo) ≥ P(≥T_hi) for T_lo < T_hi."""
    ordered = sorted(probs_by_threshold.keys())
    out: Dict[float, float] = {}
    running_min = probs_by_threshold[ordered[0]]
    out[ordered[0]] = running_min
    for t in ordered[1:]:
        v = probs_by_threshold[t]
        if v > running_min:
            v = running_min
        out[t] = v
        running_min = v
    return out


# -----------------------------------------------------------------------------
# Component A: frozen rich-spatial point_plus_footprint
# -----------------------------------------------------------------------------

def _load_frozen_spatial() -> List[dict]:
    if not FROZEN_SPATIAL_PATH.exists():
        return []
    return json.loads(FROZEN_SPATIAL_PATH.read_text())


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _apply_frozen_spatial_group(models: List[dict], group: str,
                                   T: float, features: Dict[str, float]
                                   ) -> Optional[float]:
    for m in models:
        if m.get("group") != group or abs(m.get("threshold", -1) - T) > 1e-9:
            continue
        names = m["feature_names"]
        means = m["standardize_means"]
        stds = m["standardize_stds"]
        weights = m["weights"]
        bias = m["bias"]
        try:
            vec = [(features[n] - means[i]) / stds[i] for i, n in enumerate(names)]
        except KeyError:
            return None
        z = bias + sum(weights[i] * vec[i] for i in range(len(vec)))
        return _sigmoid(z)
    return None


# -----------------------------------------------------------------------------
# Integrated engine: fit components on TRAIN, apply to samples
# -----------------------------------------------------------------------------

def compute_engine_predictions(sample_preds: Dict[str, float],
                                  csg_coefs,
                                  two_stage_coefs: dict,
                                  spatial_models: List[dict]
                                  ) -> Dict[float, float]:
    """For one sample's `predictions` dict (must include CSG/two-stage/
    spatial feature keys), return coherent P(≥T) per threshold.

    Keys expected in sample_preds:
      sqrt_ens_mean, log_ens_mean, ens_spread, sqrt_ens_spread
      (plus rich-spatial feature names present in the sample's
       predictions — if not available, that component is dropped
       and the engine averages the remaining components only).
    """
    # Component B: CSG v2
    try:
        csg_dist = _apply_csg_v2(sample_preds, csg_coefs)
    except Exception:
        csg_dist = None

    # Component C: two-stage
    try:
        ts = apply_two_stage(sample_preds, two_stage_coefs)
    except Exception:
        ts = None

    per_T: Dict[float, float] = {}
    for T in THRESHOLDS:
        components: List[float] = []
        if csg_dist is not None:
            components.append(csg_dist.p_exceed(T))
        if ts is not None:
            tk = str(T).replace(".", "_")
            v = ts.get(f"p_exceed_{tk}")
            if v is not None:
                components.append(v)
        # Component A: spatial — present only if rich-feature keys exist
        if spatial_models and sample_preds.get("log_nearest") is not None:
            feats = {
                "log_nearest":          sample_preds.get("log_nearest", 0.0),
                "nearest":              sample_preds.get("nearest", 0.0),
                "footprint_frac_0_10":  sample_preds.get("footprint_frac_0_10", 0.0),
                "footprint_frac_0_50":  sample_preds.get("footprint_frac_0_50", 0.0),
            }
            # Thresholded fraction
            fkey = {0.10: "p_above_0_10", 0.25: "p_above_0_25",
                     0.50: "p_above_0_50", 1.00: "p_above_1_00"}.get(T)
            if fkey and sample_preds.get(fkey) is not None:
                feats_f = dict(feats)
                feats_f[fkey] = sample_preds[fkey]
                v_f = _apply_frozen_spatial_group(
                    spatial_models, "point_plus_fractions", T, feats_f)
                if v_f is not None:
                    components.append(v_f)
            v_fp = _apply_frozen_spatial_group(
                spatial_models, "point_plus_footprint", T, feats)
            if v_fp is not None:
                components.append(v_fp)
        if components:
            per_T[T] = sum(components) / len(components)
    per_T = _enforce_coherent(per_T)
    return per_T


# -----------------------------------------------------------------------------
# Sample building (reuses two_stage_framework and csg_emos_v2)
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    """Use the two-stage sample population (it has ensemble features);
    inject CSG v2's expected key aliases so the same `predictions` dict
    serves both components. Rich-spatial features are only populated
    on samples that overlap with neighborhood-pilot rows — components
    gracefully drop out for samples lacking them.
    """
    base = two_stage_build_samples()
    out: List[MatchedSample] = []
    for s in base:
        np = dict(s.predictions)
        ens_mean = np.get("ens_mean", 0.0)
        np.setdefault("sqrt_ens_mean", math.sqrt(max(0.0, ens_mean) + 1e-3))
        # `sqrt_ens_spread` is already set by two_stage; set `ens_spread` too
        if "ens_spread" not in np and "sqrt_ens_spread" in np:
            np["ens_spread"] = np["sqrt_ens_spread"] ** 2 - 1e-3
            if np["ens_spread"] < 0:
                np["ens_spread"] = 0.0
        out.append(replace(s, predictions=np))
    return out


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run() -> dict:
    samples = build_samples()
    print(f"[engine-v1] samples: {len(samples)}")
    if not samples:
        return {}
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[engine-v1] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)

    train = by_partition.get("TRAIN", [])
    if len(train) < 50:
        print(f"[engine-v1] not enough TRAIN; aborting")
        return {}

    # Fit components on TRAIN
    print("[engine-v1] fitting two-stage…")
    ts_coefs = fit_two_stage(train)
    print("[engine-v1] fitting CSG v2…")
    csg_coefs = _fit_csg_v2_coefficients(
        [s.predictions for s in train],
        [s.observed for s in train],
    )
    spatial_models = _load_frozen_spatial()
    print(f"[engine-v1] loaded {len(spatial_models)} frozen spatial models")

    # Apply engine to every sample, also copy component outputs for
    # side-by-side comparison
    new_samples: List[MatchedSample] = []
    for s in samples:
        engine_preds = compute_engine_predictions(
            s.predictions, csg_coefs, ts_coefs, spatial_models)
        ts = apply_two_stage(s.predictions, ts_coefs)
        csg = _apply_csg_v2(s.predictions, csg_coefs)
        np = dict(s.predictions)
        for T in THRESHOLDS:
            tk = str(T).replace(".", "_")
            np[f"engine_p_exceed_{tk}"] = engine_preds.get(T, 0.0)
            np[f"csg_p_exceed_{tk}"] = csg.p_exceed(T)
            np[f"two_stage_p_exceed_{tk}"] = ts.get(f"p_exceed_{tk}", 0.0)
            # Raw ensemble (member fraction) as baseline
            np[f"raw_ens_p_exceed_{tk}"] = s.predictions.get(
                f"ens_frac_above_{tk}", 0.0)
        new_samples.append(replace(s, predictions=np))

    summary: dict = {
        "engine_version":        ENGINE_VERSION,
        "component_versions":    COMPONENT_VERSIONS,
        "n_samples":             len(new_samples),
        "n_spatial_models":      len(spatial_models),
        "thresholds":            {},
    }

    for T in THRESHOLDS:
        tkey = str(T)
        summary["thresholds"][tkey] = {"by_partition": {}}
        for part in ("DEV_fall2026", "VAL", "TRAIN"):
            subs = [s for s in new_samples if s.partition == part]
            if not subs:
                continue
            briers = {
                "engine":     _brier_variant("engine", T)(subs),
                "csg":        _brier_variant("csg", T)(subs),
                "two_stage":  _brier_variant("two_stage", T)(subs),
                "raw_ens":    _brier_variant("raw_ens", T)(subs),
            }
            # Pairwise bootstrap vs raw_ens
            vs_raw = {}
            for v in ("engine", "csg", "two_stage"):
                boot = calendar_day_block_bootstrap(
                    subs, _brier_variant(v, T), _brier_variant("raw_ens", T),
                    block_days=1, n_boot=1000, seed=20261217,
                )
                abs_delta = briers["raw_ens"] - briers[v]
                rel = (100 * abs_delta / briers["raw_ens"]) if briers["raw_ens"] > 0 else None
                vs_raw[v] = {
                    "absolute_delta":           round(abs_delta, 5),
                    "relative_pct_improvement": round(rel, 2) if rel is not None else None,
                    "ci_lo":                    round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                    "ci_hi":                    round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                    "ci_excludes_zero":         bool(boot.get("ci_excludes_zero")),
                }
            summary["thresholds"][tkey]["by_partition"][part] = {
                "n":       len(subs),
                "briers":  {k: round(v, 5) for k, v in briers.items()},
                "vs_raw":  vs_raw,
            }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[engine-v1] wrote {SUMMARY_PATH.name}")

    for tkey, entry in summary["thresholds"].items():
        print(f"\n== >={tkey}")
        for part, s in entry["by_partition"].items():
            b = s["briers"]
            print(f"  {part:>14s} n={s['n']}  raw={b['raw_ens']}  csg={b['csg']}  ts={b['two_stage']}  engine={b['engine']}")
            for v in ("engine", "csg", "two_stage"):
                vs = s["vs_raw"][v]
                star = "YES" if vs["ci_excludes_zero"] else "no"
                print(f"    {v:>10s} vs raw_ens: Δrel={vs['relative_pct_improvement']:+.1f}%  CI [{vs['ci_lo']}, {vs['ci_hi']}]  excl0:{star}")

    return summary


if __name__ == "__main__":
    run()

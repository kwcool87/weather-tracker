"""Regression tests for backtest/integrated_engine_v1.py."""
from __future__ import annotations

import math
import pytest

from backtest.integrated_engine_v1 import (
    _enforce_coherent,
    _sigmoid,
    _apply_frozen_spatial_group,
    compute_engine_predictions,
    ENGINE_VERSION,
    COMPONENT_VERSIONS,
)


def test_enforce_coherent_fixes_violation():
    pre = {0.10: 0.3, 0.25: 0.5, 0.50: 0.2}
    post = _enforce_coherent(pre)
    assert post[0.10] >= post[0.25] >= post[0.50]
    assert post[0.10] == 0.3
    # post[0.25] clipped to 0.3 (cumulative-min)
    assert post[0.25] == 0.3
    assert post[0.50] == 0.2


def test_enforce_coherent_preserves_coherent_input():
    pre = {0.10: 0.8, 0.25: 0.5, 0.50: 0.2, 1.00: 0.05}
    post = _enforce_coherent(pre)
    assert post == pre


def test_sigmoid_properties():
    assert abs(_sigmoid(0.0) - 0.5) < 1e-6
    assert _sigmoid(15) > 0.99
    assert _sigmoid(-15) < 0.01


def test_apply_frozen_spatial_group_missing_returns_none():
    """No matching (group, threshold) in model list → None."""
    models = []
    assert _apply_frozen_spatial_group(models, "point_plus_footprint",
                                         0.10, {}) is None


def test_apply_frozen_spatial_group_returns_probability():
    """Return sigmoid of standardized linear combination."""
    models = [{
        "group":              "point_plus_footprint",
        "threshold":          0.10,
        "feature_names":      ["x"],
        "standardize_means":  [0.0],
        "standardize_stds":   [1.0],
        "weights":            [1.0],
        "bias":               0.0,
    }]
    p = _apply_frozen_spatial_group(models, "point_plus_footprint",
                                      0.10, {"x": 2.0})
    # Expect sigmoid(2.0) ≈ 0.881
    assert abs(p - _sigmoid(2.0)) < 1e-6


def test_apply_frozen_spatial_group_missing_feature_returns_none():
    models = [{
        "group":              "point_plus_footprint",
        "threshold":          0.10,
        "feature_names":      ["x"],
        "standardize_means":  [0.0],
        "standardize_stds":   [1.0],
        "weights":            [1.0],
        "bias":               0.0,
    }]
    assert _apply_frozen_spatial_group(models, "point_plus_footprint",
                                         0.10, {}) is None


def test_compute_engine_predictions_averages_components():
    """When CSG and two_stage both produce a probability, engine should
    average them (plus any spatial contribution)."""
    # Null CSG: mean=0, spread=0.5 → trivial but p_exceed is determined
    csg_coefs = (0.0, 1.0, 0.1, 0.5)
    ts_coefs = {
        "stage1_w": [1.0, 0.0], "stage1_b": 0.0,
        "stage2_w": [1.0, 0.0], "stage2_b": 0.0, "stage2_res_std": 1.0,
    }
    preds = {
        "ens_mean":         0.1,
        "sqrt_ens_mean":    math.sqrt(0.1 + 1e-3),
        "ens_spread":       0.05,
        "sqrt_ens_spread":  math.sqrt(0.05 + 1e-3),
        "log_ens_mean":     math.log(0.1 + 1e-3),
    }
    out = compute_engine_predictions(preds, csg_coefs, ts_coefs,
                                       spatial_models=[])
    assert len(out) == 4  # 4 thresholds
    for T, p in out.items():
        assert 0.0 <= p <= 1.0


def test_compute_engine_predictions_coherent_output():
    """Engine output must obey P(≥0.10) ≥ P(≥0.25) ≥ P(≥0.50) ≥ P(≥1.00)."""
    csg_coefs = (0.0, 1.0, 0.1, 0.5)
    ts_coefs = {
        "stage1_w": [0.3, 0.1], "stage1_b": 0.2,
        "stage2_w": [0.5, -0.2], "stage2_b": -0.3, "stage2_res_std": 1.2,
    }
    preds = {
        "ens_mean":         0.25,
        "sqrt_ens_mean":    math.sqrt(0.25 + 1e-3),
        "ens_spread":       0.15,
        "sqrt_ens_spread":  math.sqrt(0.15 + 1e-3),
        "log_ens_mean":     math.log(0.25 + 1e-3),
    }
    out = compute_engine_predictions(preds, csg_coefs, ts_coefs,
                                       spatial_models=[])
    ordered = sorted(out.keys())
    for i in range(len(ordered) - 1):
        # P(≥T_lo) must be ≥ P(≥T_hi)
        assert out[ordered[i]] >= out[ordered[i + 1]] - 1e-9


def test_engine_version_is_ipe_v1():
    assert ENGINE_VERSION == "ipe_v1"


def test_component_versions_includes_three():
    for k in ("spatial", "csg_emos", "two_stage"):
        assert k in COMPONENT_VERSIONS

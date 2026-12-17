"""Regression tests for backtest/csg_emos_v2.py."""
from __future__ import annotations

import math
import pytest

from backtest.csg_emos_v2 import (
    _fit_csg_v2_coefficients,
    _apply_csg_v2,
    DELTA_FIXED,
    MIN_TRAIN_SAMPLES,
    THRESHOLDS,
)


def _make_train(n: int, seed: int = 0):
    """Synthesize n training pairs where true relationship is
    μ = 0.3 + 1.0 · √(mean). The fitter should recover ~that."""
    import random
    rng = random.Random(seed)
    preds = []
    obs = []
    for _ in range(n):
        m = max(0.0, rng.gauss(0.1, 0.2))
        sp = max(0.0, abs(m * 0.5 + rng.gauss(0.0, 0.1)))
        preds.append({"sqrt_ens_mean": math.sqrt(m + 1e-3),
                       "ens_spread": sp})
        # Observed: gamma-like noise around the forecasted mean
        true_mu = 0.3 + 1.0 * math.sqrt(m + 1e-3)
        obs.append(max(0.0, true_mu + rng.gauss(0.0, 0.2) * (0.1 + sp)))
    return preds, obs


def test_fit_csg_v2_refuses_too_few():
    with pytest.raises(RuntimeError, match="csg_v2 fit requires"):
        _fit_csg_v2_coefficients([{"sqrt_ens_mean": 0.3, "ens_spread": 0.1}] * 10,
                                     [0.1] * 10)


def test_fit_csg_v2_runs_on_enough_samples():
    preds, obs = _make_train(60)
    coefs = _fit_csg_v2_coefficients(preds, obs)
    assert len(coefs) == 4
    # The sqrt-mean weight (α1) should be positive (higher mean → higher μ)
    assert coefs[1] > 0


def test_apply_csg_v2_returns_valid_csgdist():
    preds = {"sqrt_ens_mean": 0.3, "ens_spread": 0.1}
    coefs = (0.1, 1.0, 0.2, 0.5)
    d = _apply_csg_v2(preds, coefs)
    assert d.mu > 0
    assert d.sigma > 0
    # p_exceed is a valid probability
    for T in THRESHOLDS:
        p = d.p_exceed(T)
        assert 0.0 <= p <= 1.0


def test_apply_csg_v2_floors_sigma():
    """Zero-spread input shouldn't produce a degenerate distribution."""
    preds = {"sqrt_ens_mean": 0.3, "ens_spread": 0.0}
    # Negative β0 could force sigma below floor
    coefs = (0.0, 1.0, -0.5, 0.0)
    d = _apply_csg_v2(preds, coefs)
    assert d.sigma >= 0.01


def test_thresholds_include_mandated_values():
    for T in (0.10, 0.25, 0.50, 1.00):
        assert T in THRESHOLDS


def test_min_train_samples_consistent_with_other_modules():
    """Keep in sync with calibrated_point_vs_spatial_v2 / operating_windows_v2."""
    assert MIN_TRAIN_SAMPLES == 50


def test_delta_held_fixed():
    """δ held fixed at 0.5"; documented as a deferred correction."""
    assert DELTA_FIXED == 0.5


def test_apply_csg_v2_higher_mean_yields_higher_exceedance():
    """Higher sqrt_ens_mean (holding spread constant) should produce
    higher P(≥threshold)."""
    coefs = (0.0, 1.0, 0.2, 0.5)
    low = _apply_csg_v2({"sqrt_ens_mean": 0.1, "ens_spread": 0.1}, coefs)
    high = _apply_csg_v2({"sqrt_ens_mean": 1.0, "ens_spread": 0.1}, coefs)
    assert high.p_exceed(0.10) > low.p_exceed(0.10)
    assert high.p_exceed(0.50) > low.p_exceed(0.50)

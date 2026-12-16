"""Tests for the CSG EMOS module."""

import math

from backtest.csg_emos import (
    _gamma_lower_regularised, gamma_cdf_shape_scale,
    CSGDist, crps_csg, fit_csg_coefficients,
)


def test_gamma_lower_at_zero_is_zero():
    assert _gamma_lower_regularised(2.0, 0.0) == 0.0


def test_gamma_lower_large_x_approaches_one():
    # Gamma lower regularised P(a, x) → 1 as x → ∞
    assert _gamma_lower_regularised(2.0, 100.0) > 0.999


def test_gamma_lower_shape_one_is_exponential():
    # Gamma(1, 1) = Exp(1), so P(1, x) = 1 - exp(-x)
    for x in (0.5, 1.0, 2.0):
        expected = 1 - math.exp(-x)
        actual = _gamma_lower_regularised(1.0, x)
        assert abs(actual - expected) < 1e-4


def test_gamma_cdf_shape_scale_handles_shape_scale_param():
    # Gamma(shape=2, scale=1) has mean 2. P(≤2) ≈ 0.594
    v = gamma_cdf_shape_scale(2.0, 2.0, 1.0)
    assert 0.55 < v < 0.65


def test_csgdist_pdry_positive_with_small_mu_and_positive_delta():
    # δ = 0.5, μ = 0.1 → censored mass at zero is substantial
    d = CSGDist(mu=0.1, sigma=0.3, delta=0.5)
    assert 0.0 < d.p_dry() < 1.0


def test_csgdist_cdf_monotonic():
    d = CSGDist(mu=0.5, sigma=0.4, delta=0.5)
    prev = -1.0
    for y in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0):
        cur = d.cdf(y)
        assert cur >= prev - 1e-9
        prev = cur


def test_csgdist_cdf_zero_before_origin():
    d = CSGDist(mu=0.5, sigma=0.4, delta=0.5)
    assert d.cdf(-1.0) == 0.0


def test_csgdist_quantile_median_in_range():
    d = CSGDist(mu=1.0, sigma=0.5, delta=0.5)
    q50 = d.quantile(0.5)
    # Median should be positive and less than mu * 10
    assert 0.0 < q50 < 5.0
    # CDF at quantile should ~ match
    assert abs(d.cdf(q50) - 0.5) < 0.02


def test_crps_zero_when_forecast_matches_observation():
    # A degenerate narrow CSG centred on y should have near-zero CRPS
    y = 0.5
    d = CSGDist(mu=y, sigma=0.01, delta=0.5)
    assert crps_csg(d, y) < 0.05


def test_fit_csg_returns_defaults_on_small_sample():
    # Fewer than 20 training points → fall back to defaults
    coefs = fit_csg_coefficients([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert coefs == (0.0, 1.0, 0.1, 0.5)


def test_fit_csg_produces_lower_crps_than_defaults():
    # Generate 50 synthetic days: forecast ~ observed with light noise
    import random
    rng = random.Random(42)
    forecasts = []
    observed = []
    for _ in range(50):
        f = abs(rng.gauss(0.3, 0.3))  # some dry, some wet
        o = max(0.0, f + rng.gauss(0.0, 0.1))
        forecasts.append(f)
        observed.append(o)
    # Default fit
    default_coefs = (0.0, 1.0, 0.1, 0.5)
    def _mean_crps(coefs):
        total = 0.0
        for f, o in zip(forecasts, observed):
            d = CSGDist(coefs[0] + coefs[1] * f,
                         coefs[2] + coefs[3] * f, 0.5)
            total += crps_csg(d, o)
        return total / len(forecasts)
    default_crps = _mean_crps(default_coefs)
    fitted = fit_csg_coefficients(forecasts, observed)
    fitted_crps = _mean_crps(fitted)
    # Fit should be at least as good as default (allowing numerical slop)
    assert fitted_crps <= default_crps + 1e-6

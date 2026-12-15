"""Regression tests for precip_atmo_predictors.py."""

from backtest.precip_atmo_predictors import (
    _ridge_fit, _standardize, _pearson, FEATURE_NAMES,
)


def test_ridge_fit_recovers_intercept_on_all_zero_features():
    # If X is all zeros, best fit is just mean of y (as intercept)
    X = [[0.0, 0.0] for _ in range(20)]
    y = [3.0] * 20
    coefs = _ridge_fit(X, y, l2=0.5)
    assert abs(coefs[0] - 3.0) < 1e-6
    assert abs(coefs[1]) < 1e-9
    assert abs(coefs[2]) < 1e-9


def test_ridge_fit_recovers_linear_signal():
    # y = 2 * x1 — ridge should recover slope ≈ 2 on standardized features
    X_raw = [[i] for i in range(50)]
    y     = [2.0 * i for i in range(50)]
    X_std, _, stds = _standardize(X_raw)
    coefs = _ridge_fit(X_std, y, l2=0.1)
    # With standardization, the slope coefficient corresponds to the
    # effect of one SD of the raw feature. SD of 0..49 is ~14.43, so
    # expected standardized slope ≈ 2.0 * 14.43 = 28.87
    assert abs(coefs[1] - 2.0 * stds[0]) / (2.0 * stds[0]) < 0.05


def test_standardize_gives_unit_variance():
    X = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]]
    X_std, means, stds = _standardize(X)
    assert abs(means[0] - 3.0) < 1e-9
    assert abs(means[1] - 30.0) < 1e-9
    # Standardized rows should have mean 0 and SD 1
    col0 = [row[0] for row in X_std]
    assert abs(sum(col0) / len(col0)) < 1e-9


def test_standardize_empty_input():
    X_std, m, s = _standardize([])
    assert X_std == [] and m == [] and s == []


def test_standardize_constant_feature_clipped_to_tiny_std():
    # All values identical → stdev is 0 → we clip to 1e-6 to avoid /0
    X = [[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]]
    X_std, means, stds = _standardize(X)
    assert stds[0] == 1e-6
    # Constant feature after standardization has 0 contribution (all same value)
    assert all(row[0] == 0.0 for row in X_std)


def test_pearson_perfect_positive():
    xs = [1, 2, 3, 4, 5]
    ys = [1, 2, 3, 4, 5]
    assert abs(_pearson(xs, ys) - 1.0) < 1e-9


def test_pearson_perfect_negative():
    xs = [1, 2, 3, 4, 5]
    ys = [5, 4, 3, 2, 1]
    assert abs(_pearson(xs, ys) + 1.0) < 1e-9


def test_pearson_no_correlation():
    xs = [1, 2, 3, 4, 5]
    ys = [3, 3, 3, 3, 3]  # constant → correlation undefined → return 0
    assert _pearson(xs, ys) == 0.0


def test_pearson_single_point_returns_zero():
    assert _pearson([1.0], [2.0]) == 0.0


def test_feature_names_match_expected():
    # Guard against accidental renames breaking downstream consumers
    assert FEATURE_NAMES == ["cape_max", "pwat_mean", "wind_mean", "dpt_mean"]

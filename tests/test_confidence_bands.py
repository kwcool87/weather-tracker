"""Tests for backtest/precip_confidence_bands.py."""

from backtest.precip_confidence_bands import _apply_ridge


def test_apply_ridge_intercept_only():
    # coefs = [intercept] only, no features
    assert _apply_ridge([5.0], []) == 5.0


def test_apply_ridge_linear_combination():
    # y = 1 + 2*x1 + 3*x2
    coefs = [1.0, 2.0, 3.0]
    assert _apply_ridge(coefs, [1.0, 1.0]) == 6.0
    assert _apply_ridge(coefs, [0.0, 0.0]) == 1.0
    assert _apply_ridge(coefs, [-1.0, 2.0]) == 1.0 - 2.0 + 6.0


def test_apply_ridge_empty_returns_zero():
    assert _apply_ridge([], [1.0, 2.0]) == 0.0

"""Regression tests for stage1_nbm_blend.py."""

from backtest.stage1_nbm_blend import _platt_fit, _platt_predict


def test_platt_predict_is_bounded_in_unit_interval():
    # Any coefficients should produce probabilities in [0, 1]
    coefs = (10.0, 10.0, 10.0)
    assert 0.0 <= _platt_predict(coefs, 0.5, 0.5) <= 1.0
    coefs = (-10.0, -10.0, -10.0)
    assert 0.0 <= _platt_predict(coefs, 0.5, 0.5) <= 1.0


def test_platt_fit_learns_a_wet_signal():
    # When y is strongly correlated with p_a, the fit should favor p_a
    # with a positive coefficient
    pa = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    pb = [0.5] * 10  # No signal
    y  = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    coefs = _platt_fit(pa, pb, y)
    # Predict at pa=0.95 → should be high
    p_hi = _platt_predict(coefs, 0.95, 0.5)
    # Predict at pa=0.1 → should be low
    p_lo = _platt_predict(coefs, 0.1, 0.5)
    assert p_hi > p_lo


def test_platt_fit_empty_returns_default():
    coefs = _platt_fit([], [], [])
    # Default is (0, 1, 1) — produces sigmoid of p_a + p_b
    assert coefs == (0.0, 1.0, 1.0)


def test_platt_fit_handles_all_wet():
    # Pathological: all observations wet. Fit should still produce
    # a usable set of coefficients (bias adjusts upward)
    pa = [0.5] * 20
    pb = [0.5] * 20
    y  = [1.0] * 20
    coefs = _platt_fit(pa, pb, y)
    # Predicted probability at mean inputs should be high
    p = _platt_predict(coefs, 0.5, 0.5)
    assert p > 0.5

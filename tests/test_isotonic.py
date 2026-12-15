"""Regression tests for backtest/isotonic.py."""

from backtest.isotonic import fit_isotonic, predict_isotonic


def test_empty_inputs_return_empty_calibration():
    assert fit_isotonic([], []) == []
    assert fit_isotonic([1.0], []) == []
    assert fit_isotonic([], [1.0]) == []
    # Mismatched lengths also yield empty
    assert fit_isotonic([0.1, 0.2], [1.0]) == []


def test_monotone_signal_recovered():
    # Already monotone — PAV should leave it alone
    x = [0.1, 0.3, 0.5, 0.7, 0.9]
    y = [0.0, 0.25, 0.5, 0.75, 1.0]
    cal = fit_isotonic(x, y)
    for xi, yi in zip(x, y):
        assert abs(predict_isotonic(cal, xi) - yi) < 1e-9


def test_pav_pools_violators():
    # Classic PAV example: violator in position 2 gets pooled with its
    # neighbours. Pool-adjacent-violators merges [0.6, 0.3, 0.9] into
    # blocks until non-decreasing.
    x = [0.1, 0.3, 0.5, 0.7]
    y = [0.6, 0.3, 0.9, 0.95]
    cal = fit_isotonic(x, y)
    y_hat = [p[1] for p in cal]
    # The first two values violate: 0.6 > 0.3. They pool to (0.6+0.3)/2
    # = 0.45. Then 0.45, 0.9, 0.95 is monotone — stop.
    assert abs(y_hat[0] - 0.45) < 1e-9
    assert abs(y_hat[1] - 0.45) < 1e-9
    assert abs(y_hat[2] - 0.9)  < 1e-9
    assert abs(y_hat[3] - 0.95) < 1e-9


def test_predict_clamps_at_endpoints():
    cal = fit_isotonic([0.2, 0.5, 0.8], [0.1, 0.4, 0.9])
    # Below first x → first y_hat
    assert predict_isotonic(cal, 0.0) == cal[0][1]
    assert predict_isotonic(cal, -5.0) == cal[0][1]
    # Above last x → last y_hat
    assert predict_isotonic(cal, 1.0) == cal[-1][1]
    assert predict_isotonic(cal, 99.0) == cal[-1][1]


def test_predict_step_interpolates():
    cal = fit_isotonic([0.2, 0.5, 0.8], [0.1, 0.4, 0.9])
    # At each training point, exact
    assert abs(predict_isotonic(cal, 0.2) - 0.1) < 1e-9
    assert abs(predict_isotonic(cal, 0.5) - 0.4) < 1e-9
    assert abs(predict_isotonic(cal, 0.8) - 0.9) < 1e-9
    # Between 0.2 and 0.5 → floor's y (step to the left)
    assert abs(predict_isotonic(cal, 0.3) - 0.1) < 1e-9
    assert abs(predict_isotonic(cal, 0.49) - 0.1) < 1e-9
    # Between 0.5 and 0.8 → 0.5's y
    assert abs(predict_isotonic(cal, 0.6) - 0.4) < 1e-9
    assert abs(predict_isotonic(cal, 0.79) - 0.4) < 1e-9


def test_predict_empty_calibration_returns_raw():
    # Fallback for degenerate case
    assert predict_isotonic([], 0.42) == 0.42


def test_all_zero_outcomes_calibrate_to_zero():
    # Edge case: all observations are negative → any raw prob should
    # map to 0
    cal = fit_isotonic([0.1, 0.3, 0.5, 0.9], [0.0, 0.0, 0.0, 0.0])
    for raw in (0.0, 0.1, 0.5, 0.9, 1.0):
        assert predict_isotonic(cal, raw) == 0.0


def test_all_one_outcomes_calibrate_to_one():
    # Edge case: all positive → calibrated 1
    cal = fit_isotonic([0.1, 0.3, 0.5, 0.9], [1.0, 1.0, 1.0, 1.0])
    for raw in (0.0, 0.1, 0.5, 0.9, 1.0):
        assert predict_isotonic(cal, raw) == 1.0


def test_duplicate_x_handled():
    # Several samples at the same raw probability — PAV should still
    # work (ties on x don't matter since we're pooling anyway)
    x = [0.5, 0.5, 0.5, 0.5]
    y = [0.0, 1.0, 0.0, 1.0]
    cal = fit_isotonic(x, y)
    # Mean outcome at x=0.5 is 0.5 — calibration should return 0.5
    assert abs(predict_isotonic(cal, 0.5) - 0.5) < 1e-9

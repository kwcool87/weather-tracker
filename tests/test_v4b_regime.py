"""Regression tests for v4b_regime_bias.py."""

from backtest.v4b_regime_bias import _tercile_cuts, _classify


def test_tercile_cuts_on_uniform_data():
    values = list(range(100))  # 0..99
    t33, t67 = _tercile_cuts(values)
    assert t33 == 33
    assert t67 == 67


def test_tercile_cuts_empty_returns_zeros():
    t33, t67 = _tercile_cuts([])
    assert t33 == 0.0 and t67 == 0.0


def test_classify_boundaries():
    assert _classify(10.0, 20.0, 40.0) == "low"
    assert _classify(20.0, 20.0, 40.0) == "mid"
    assert _classify(30.0, 20.0, 40.0) == "mid"
    assert _classify(40.0, 20.0, 40.0) == "high"
    assert _classify(50.0, 20.0, 40.0) == "high"


def test_classify_handles_equal_cuts():
    # Pathological case: all tercile cuts equal (e.g. sparse data)
    # Nothing classifies as "low" or "mid"
    assert _classify(5.0, 10.0, 10.0) == "low"
    assert _classify(10.0, 10.0, 10.0) == "high"
    assert _classify(15.0, 10.0, 10.0) == "high"

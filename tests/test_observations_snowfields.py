"""Tests that the observation store carries the new snow_in/snowd_in
columns from ASOS without breaking existing plausibility checks."""

from backtest.observations import PLAUSIBLE, _plausible, acquire


def test_snow_in_plausible_range_in_table():
    assert "snow_in" in PLAUSIBLE
    assert PLAUSIBLE["snow_in"] == (0.0, 60.0)


def test_snowd_in_plausible_range_in_table():
    assert "snowd_in" in PLAUSIBLE
    assert PLAUSIBLE["snowd_in"] == (0.0, 100.0)


def test_snow_in_plausibility_boundaries():
    """0 snow = valid (dry day). 60 inches is the upper plausible bound
    for Indiana — far beyond any sane event; 70 should reject."""
    assert _plausible("snow_in", 0.0) is True
    assert _plausible("snow_in", 2.5) is True
    assert _plausible("snow_in", 60.0) is True
    assert _plausible("snow_in", -1.0) is False
    assert _plausible("snow_in", 70.0) is False


def test_snowd_in_plausibility_boundaries():
    assert _plausible("snowd_in", 0.0) is True
    assert _plausible("snowd_in", 24.0) is True
    assert _plausible("snowd_in", 100.0) is True
    assert _plausible("snowd_in", -1.0) is False
    assert _plausible("snowd_in", 200.0) is False


def test_acquire_accepts_require_snow_field_kwarg():
    """Smoke check: acquire() signature exposes the new flag without
    requiring network — we don't call it against the real endpoint."""
    import inspect
    sig = inspect.signature(acquire)
    assert "require_snow_field" in sig.parameters
    assert sig.parameters["require_snow_field"].default is False

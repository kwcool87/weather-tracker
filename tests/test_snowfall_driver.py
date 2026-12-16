"""Tests for the historical snowfall evaluation driver (no network)."""

from unittest.mock import patch

from backtest.snowfall_driver import (
    _collapse_per_day, _score_event_threshold, EVENT_THRESHOLD_IN,
)


def test_collapse_takes_max_snow_across_inits():
    per_init = {
        ("IND", "2026-01-01T00:00:00+00:00"): {
            "2026-01-03": {"snow_in": 1.2, "liquid_in": 0.1,
                            "snow_fraction": 0.8, "mixed_fraction": 0.2,
                            "rain_fraction": 0.0, "n_hours": 24},
        },
        ("IND", "2026-01-02T00:00:00+00:00"): {
            "2026-01-03": {"snow_in": 3.0, "liquid_in": 0.25,
                            "snow_fraction": 1.0, "mixed_fraction": 0.0,
                            "rain_fraction": 0.0, "n_hours": 24},
        },
    }
    out = _collapse_per_day(per_init)
    assert out["2026-01-03"]["snow_in"] == 3.0  # larger win


def test_collapse_different_days_preserved():
    per_init = {
        ("A", "2026-01-01T00:00:00+00:00"): {
            "2026-01-02": {"snow_in": 2.0, "liquid_in": 0.2,
                            "snow_fraction": 1, "mixed_fraction": 0,
                            "rain_fraction": 0, "n_hours": 24},
            "2026-01-03": {"snow_in": 0.5, "liquid_in": 0.05,
                            "snow_fraction": 1, "mixed_fraction": 0,
                            "rain_fraction": 0, "n_hours": 24},
        },
    }
    out = _collapse_per_day(per_init)
    assert out["2026-01-02"]["snow_in"] == 2.0
    assert out["2026-01-03"]["snow_in"] == 0.5


def test_event_threshold_perfect_hit():
    pairs = [(0.5, 0.5), (1.0, 1.0), (0.0, 0.0), (2.0, 2.0)]
    s = _score_event_threshold(pairs, 0.1)
    assert s["pod"] == 1.0
    assert s["far"] == 0.0
    assert s["csi"] == 1.0
    assert s["n_obs_events"] == 3


def test_event_threshold_all_missed():
    pairs = [(0.0, 0.5), (0.0, 1.0), (0.0, 2.0)]
    s = _score_event_threshold(pairs, 0.1)
    assert s["pod"] == 0.0
    assert s["csi"] == 0.0
    assert s["n_obs_events"] == 3


def test_event_threshold_all_false_alarm():
    pairs = [(0.5, 0.0), (1.0, 0.0), (0.2, 0.0)]
    s = _score_event_threshold(pairs, 0.1)
    assert s["far"] == 1.0
    assert s["pod"] is None   # no observed events; POD undefined
    assert s["n_obs_events"] == 0


def test_event_threshold_handles_empty_pairs():
    s = _score_event_threshold([], 0.1)
    assert s["pod"] is None
    assert s["far"] is None
    assert s["csi"] is None
    assert s["n_obs_events"] == 0


def test_event_threshold_in_default_is_tenth():
    assert EVENT_THRESHOLD_IN == 0.1


# --- V2 wet-bulb classifier tests ---


def test_wet_bulb_approximation_matches_third_rule():
    from backtest.snowfall import _wet_bulb_f
    # When T == Td (saturated), Tw == T
    assert abs(_wet_bulb_f(30.0, 30.0) - 30.0) < 1e-9
    # T=40, Td=28 → depression=12 → Tw ≈ 40 - 12/3 = 36
    assert abs(_wet_bulb_f(40.0, 28.0) - 36.0) < 1e-9


def test_wetbulb_classifies_snow_at_wet_bulb_32():
    from backtest.snowfall import classify_precip_type_wetbulb
    # Tdry=37, Tdw=26 → Tw ≈ 37 - 11/3 = 33.33 → MIXED (dry-bulb V1
    # would say MIXED too, but on different ground)
    assert classify_precip_type_wetbulb(37.0, 26.0) == "MIXED"
    # Tdry=36, Tdw=24 → Tw ≈ 36 - 12/3 = 32 → SNOW (V1 says MIXED
    # because t_f >= 32)
    assert classify_precip_type_wetbulb(36.0, 24.0) == "SNOW"


def test_wetbulb_warm_dewpoint_still_rain():
    from backtest.snowfall import classify_precip_type_wetbulb
    # Tdry=38, Tdw=36 → Tw ≈ 37.33 → RAIN
    assert classify_precip_type_wetbulb(38.0, 36.0) == "RAIN"


def test_wetbulb_falls_back_on_missing_dewpoint():
    from backtest.snowfall import classify_precip_type_wetbulb
    assert classify_precip_type_wetbulb(30.0, None) == "MIXED"  # V1 behavior
    assert classify_precip_type_wetbulb(40.0, None) == "RAIN"


def test_wetbulb_distinct_from_drybulb_on_low_depression():
    """At cold temps with low depression, dry-bulb and wet-bulb agree."""
    from backtest.snowfall import (classify_precip_type,
                                     classify_precip_type_wetbulb)
    # Tdry=28, Tdw=27 (depression=1) → V1 says SNOW, V2 says SNOW
    assert classify_precip_type(28.0, 27.0) == "SNOW"
    assert classify_precip_type_wetbulb(28.0, 27.0) == "SNOW"


def test_daily_snowfall_accepts_classifier_kwarg():
    """Verify the daily_snowfall_in function signature accepts a
    classifier parameter."""
    from backtest.snowfall import (daily_snowfall_in,
                                     classify_precip_type_wetbulb)
    # Empty records → empty output (just exercise the signature)
    out = daily_snowfall_in([], classifier=classify_precip_type_wetbulb)
    assert out == {} or isinstance(out, dict)

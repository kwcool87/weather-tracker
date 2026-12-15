"""Regression tests for multimodel_precip.py and multimodel_nbm_pop.py."""

import pytest

from backtest.multimodel_precip import _skill_weights, MIN_TRAIN_N, SHRINK_K
from backtest.multimodel_nbm_pop import _daily_p_wet_from_nbm


def test_skill_weights_untested_models_equal():
    # No training errors → equal weight
    w = _skill_weights(["hrrr", "gfs"], {"hrrr": [], "gfs": []})
    assert abs(w["hrrr"] - 0.5) < 1e-9
    assert abs(w["gfs"]  - 0.5) < 1e-9


def test_skill_weights_below_min_train_falls_back_to_equal():
    # Fewer than MIN_TRAIN_N training errors → equal weight
    few = [0.1] * (MIN_TRAIN_N - 1)
    w = _skill_weights(["hrrr", "gfs"], {"hrrr": few, "gfs": few})
    assert abs(w["hrrr"] - 0.5) < 1e-9
    assert abs(w["gfs"]  - 0.5) < 1e-9


def test_skill_weights_favor_lower_error_model():
    # HRRR much more accurate than GFS once both have ≥MIN_TRAIN_N
    n = MIN_TRAIN_N + 50  # well above shrinkage anchor
    errs = {"hrrr": [0.01] * n, "gfs": [0.10] * n}
    w = _skill_weights(["hrrr", "gfs"], errs)
    assert w["hrrr"] > w["gfs"]
    # Weights normalize to 1
    assert abs(w["hrrr"] + w["gfs"] - 1.0) < 1e-9


def test_skill_weights_normalize_to_one():
    n = MIN_TRAIN_N + 50
    errs = {"hrrr": [0.03] * n, "gfs": [0.05] * n}
    w = _skill_weights(["hrrr", "gfs"], errs)
    assert abs(sum(w.values()) - 1.0) < 1e-9


def test_nbm_pop_daily_aggregation_compounds_independent_hours():
    # 24 hours, each with 10% NBM-PoP → P_day = 1 - 0.9**24 ≈ 0.9202
    records = []
    for fxx in range(1, 25):
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "value": 10.0,  # percent
            "variable": "APCP_srf",
        })
    daily = _daily_p_wet_from_nbm(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    assert key in daily
    total_p = sum(b["p_day"] * b["n_hours"] / 24 for b in daily[key].values())
    # Combined across all local days this init touched, total prob should
    # reflect the compound. A rough sanity check: there's SOME probability.
    # Specific value depends on how local-ET date boundaries carve the 24 hrs.
    assert 0.5 < total_p < 1.0


def test_nbm_pop_clamps_values_to_valid_range():
    # NBM occasionally publishes slightly out-of-range values
    records = [{
        "station_id": "IND",
        "init_datetime": "2026-11-01T06:00:00+00:00",
        "fxx": 1,
        "value": 105.0,  # bogus > 100
        "variable": "APCP_srf",
    }, {
        "station_id": "IND",
        "init_datetime": "2026-11-01T06:00:00+00:00",
        "fxx": 2,
        "value": -0.5,  # bogus < 0
        "variable": "APCP_srf",
    }]
    daily = _daily_p_wet_from_nbm(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    assert key in daily
    for day_rec in daily[key].values():
        assert 0.0 <= day_rec["p_day"] <= 1.0


def test_nbm_pop_zero_probability_everywhere_is_zero_day_prob():
    records = []
    for fxx in range(1, 25):
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "value": 0.0,
            "variable": "APCP_srf",
        })
    daily = _daily_p_wet_from_nbm(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    for day_rec in daily[key].values():
        assert day_rec["p_day"] == 0.0


def test_nbm_pop_hundred_probability_one_hour_is_one_day_prob():
    # A single 100% hour means certain rain today
    records = [{
        "station_id": "IND",
        "init_datetime": "2026-11-01T06:00:00+00:00",
        "fxx": 10,
        "value": 100.0,
        "variable": "APCP_srf",
    }]
    daily = _daily_p_wet_from_nbm(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    for day_rec in daily[key].values():
        if day_rec["p_day"] > 0:
            assert abs(day_rec["p_day"] - 1.0) < 1e-9

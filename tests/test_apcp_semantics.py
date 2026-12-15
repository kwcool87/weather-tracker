"""Regression tests for backtest/apcp_semantics.py."""

import pytest

from backtest.apcp_semantics import (
    daily_apcp_in_per_model,
    _hrrr_hourly, _nbm_hourly, _gfs_hourly,
)


def test_hrrr_cumulative_diffed_to_hourly():
    # HRRR values cumulative since init: 0, 0, 0.02, 0.03, 0.05
    fxx_vals = {1: 0.0, 2: 0.0, 3: 0.02, 4: 0.03, 5: 0.05}
    hourly = _hrrr_hourly(fxx_vals)
    assert abs(hourly[3] - 0.02) < 1e-9
    assert abs(hourly[4] - 0.01) < 1e-9
    assert abs(hourly[5] - 0.02) < 1e-9


def test_nbm_values_are_already_hourly():
    # NBM values are per-hour accumulations, not cumulative
    fxx_vals = {1: 3.0, 2: 4.0, 3: 4.0, 4: 6.0, 5: 7.0}
    hourly = _nbm_hourly(fxx_vals)
    assert hourly[1] == 3.0
    assert hourly[2] == 4.0
    assert hourly[3] == 4.0
    # Non-monotone input should pass through, not get diffed
    assert hourly[4] == 6.0


def test_nbm_negative_values_clamped_to_zero():
    # NBM can occasionally publish tiny negatives from reanalysis noise
    fxx_vals = {1: 3.0, 2: -0.5, 3: 2.0}
    hourly = _nbm_hourly(fxx_vals)
    assert hourly[2] == 0.0


def test_gfs_windowed_cumulative_diffed_per_window():
    # GFS cumulates within each 6-hour window and resets
    # Window 0 (fxx 1-6): 0, 0, 0, 0, 0, 0 → all 0 hourly
    # Window 1 (fxx 7-12): 0, 0, 0, 0, 0, 0 → all 0
    # Window 2 (fxx 13-18): 0.0625, 0.125, 0.1875, 0.25, 0.4375, 0.75
    #   (cumulative within window) → diffs 0.0625, 0.0625, 0.0625,
    #   0.0625, 0.1875, 0.3125
    # Window 3 (fxx 19-24): 0.125, 0.125, 0.1875, 0.8125, 1.1875, 1.375
    #   → diffs 0.125, 0, 0.0625, 0.625, 0.375, 0.1875
    fxx_vals = {
        1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0,
        7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0, 11: 0.0, 12: 0.0,
        13: 0.0625, 14: 0.125, 15: 0.1875, 16: 0.25, 17: 0.4375, 18: 0.75,
        19: 0.125, 20: 0.125, 21: 0.1875, 22: 0.8125, 23: 1.1875, 24: 1.375,
    }
    hourly = _gfs_hourly(fxx_vals)
    # Window 2 checks
    assert abs(hourly[13] - 0.0625) < 1e-9  # first hour of window reset
    assert abs(hourly[18] - 0.3125) < 1e-9  # 0.75 - 0.4375
    # Window 3 checks
    assert abs(hourly[19] - 0.125)  < 1e-9  # first hour of new window
    assert abs(hourly[22] - 0.625)  < 1e-9  # 0.8125 - 0.1875
    assert abs(hourly[24] - 0.1875) < 1e-9  # 1.375 - 1.1875


def test_gfs_window_boundary_is_at_six_hour_marks():
    # Ensure that fxx 6 is end of window 0 and fxx 7 is start of window 1
    fxx_vals = {6: 5.0, 7: 1.0}
    hourly = _gfs_hourly(fxx_vals)
    assert hourly[6] == 5.0  # end of window 0: cumulative 0 → 5.0
    # fxx 7 is start of new window — treated as 0 → 1.0
    assert hourly[7] == 1.0


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="unknown model"):
        daily_apcp_in_per_model([], "ecmwf_whatever")


def test_hrrr_day_aggregation_matches_old_behavior():
    # Cumulative over 24 hours → one local day with 24 hours of coverage
    records = []
    for fxx in range(1, 25):
        records.append({
            "variable": "APCP_srf",
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "value": fxx * 0.1,  # 0.1 mm per hour, cumulative
        })
    daily = daily_apcp_in_per_model(records, "hrrr")
    key = ("IND", "2026-11-01T06:00:00+00:00")
    assert key in daily
    # Total over 24 hours = 24 * 0.1 = 2.4 mm = 0.0945 inches
    total_accum = sum(b["accum_in"] for b in daily[key].values())
    assert abs(total_accum - 2.4 * 0.0393700787) < 1e-6


def test_nbm_day_aggregation_sums_hourly_increments():
    # NBM values are already hourly — daily total should just sum them
    records = []
    for fxx in range(1, 25):
        records.append({
            "variable": "APCP_srf",
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "value": 0.5,  # 0.5 mm per hour
        })
    daily = daily_apcp_in_per_model(records, "nbm")
    key = ("IND", "2026-11-01T06:00:00+00:00")
    assert key in daily
    total_accum = sum(b["accum_in"] for b in daily[key].values())
    # 24 * 0.5 = 12 mm = 0.4724 inches
    assert abs(total_accum - 12.0 * 0.0393700787) < 1e-6

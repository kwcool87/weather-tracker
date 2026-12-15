"""Tests for the GEFS APCP semantic in apcp_semantics.py."""

from backtest.apcp_semantics import _gefs_mean_hourly, daily_apcp_in_per_model


def test_gefs_mean_skips_3hour_subwindows():
    # fxx 3 is a 3-hour subwindow; fxx 6 is the first 6-hour total
    fxx_vals = {3: 0.5, 6: 1.2, 9: 0.4, 12: 1.8, 15: 0.9, 18: 2.4}
    hourly = _gefs_mean_hourly(fxx_vals)
    # Only fxx multiples of 6 contribute → three 6-hour windows:
    # [1..6], [7..12], [13..18]
    assert set(hourly.keys()) == set(range(1, 19))
    # fxx 6 → 1.2 mm distributed over hours 1..6 at 0.2 mm each
    for h in range(1, 7):
        assert abs(hourly[h] - 0.2) < 1e-9
    # fxx 12 → 1.8 mm distributed over hours 7..12 at 0.3 mm each
    for h in range(7, 13):
        assert abs(hourly[h] - 0.3) < 1e-9
    # fxx 18 → 2.4 mm distributed over hours 13..18 at 0.4 mm each
    for h in range(13, 19):
        assert abs(hourly[h] - 0.4) < 1e-9


def test_gefs_mean_handles_empty_input():
    assert _gefs_mean_hourly({}) == {}


def test_gefs_mean_clips_negatives():
    # If a value is accidentally negative, clamp to 0
    fxx_vals = {6: -0.5, 12: 1.0}
    hourly = _gefs_mean_hourly(fxx_vals)
    for h in range(1, 7):
        assert hourly[h] == 0.0
    for h in range(7, 13):
        assert abs(hourly[h] - 1.0 / 6) < 1e-9


def test_daily_apcp_in_per_model_recognizes_gefs_mean():
    records = []
    # One init, first 24 hours
    for fxx in (6, 12, 18, 24):
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "value": 6.0,  # 6 mm per 6-hour window → 1 mm/hour
            "variable": "APCP_srf",
        })
    daily = daily_apcp_in_per_model(records, "gefs_mean")
    key = ("IND", "2026-11-01T06:00:00+00:00")
    assert key in daily
    total = sum(b["accum_in"] for b in daily[key].values())
    # 4 windows × 6 mm = 24 mm = 0.9449 inches
    assert abs(total - 24 * 0.0393700787) < 1e-6

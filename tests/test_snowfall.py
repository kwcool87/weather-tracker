"""Tests for backtest/snowfall.py."""

from backtest.snowfall import (
    classify_precip_type, snow_to_liquid_ratio,
    daily_snowfall_in,
    RAIN_T_MIN, SNOW_T_MAX, DEWPOINT_DEPRESSION_SNOW, SLR_MIN, SLR_MAX,
    KELVIN_TO_F, MM_TO_IN,
)


def test_classify_warm_is_rain():
    assert classify_precip_type(50.0, 48.0) == "RAIN"
    assert classify_precip_type(36.0, 32.0) == "RAIN"  # boundary


def test_classify_cold_saturated_is_snow():
    # 25°F with dpt 24°F → depression 1°F < 2°F → SNOW
    assert classify_precip_type(25.0, 24.0) == "SNOW"


def test_classify_cold_dry_is_mixed():
    # 25°F with dpt 20°F → depression 5°F > 2°F → MIXED (uncertain)
    assert classify_precip_type(25.0, 20.0) == "MIXED"


def test_classify_borderline_is_mixed():
    # 34°F → between RAIN (36+) and SNOW (<32) → MIXED
    assert classify_precip_type(34.0, 32.0) == "MIXED"


def test_classify_missing_dewpoint_defaults_to_mixed():
    # Cold with no dpt data → cautious MIXED
    assert classify_precip_type(25.0, None) == "MIXED"


def test_slr_warm_floor():
    # Above freezing → floor
    assert snow_to_liquid_ratio(40.0) == SLR_MIN


def test_slr_at_freezing():
    # 32°F → floor (would be 12 but it's at threshold; returns SLR_MIN per implementation)
    # Our logic: T >= 32 returns SLR_MIN
    assert snow_to_liquid_ratio(32.0) == SLR_MIN


def test_slr_cold_increases():
    # Colder → higher SLR
    slr_30 = snow_to_liquid_ratio(30.0)
    slr_20 = snow_to_liquid_ratio(20.0)
    slr_10 = snow_to_liquid_ratio(10.0)
    assert slr_30 < slr_20 < slr_10


def test_slr_clipped_at_max():
    # Extremely cold → clipped at SLR_MAX
    assert snow_to_liquid_ratio(-30.0) == SLR_MAX


def test_daily_snowfall_pure_rain_day_no_snow():
    # 24 hours of rain (warm temps, trace precip each hour)
    records = []
    # cumulative apcp
    cum = 0.0
    for fxx in range(1, 25):
        cum += 0.5  # 0.5 mm/hr, cumulative
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "variable": "APCP_srf",
            "value": cum,
        })
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "variable": "TMP_2m",
            "value": 287.0,  # ≈ 57°F
        })
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "variable": "DPT_2m",
            "value": 283.0,
        })
    daily = daily_snowfall_in(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    totals = {day: b["snow_in"] for day, b in daily[key].items()}
    assert all(s == 0.0 for s in totals.values())


def test_daily_snowfall_cold_saturated_produces_snow():
    # 24 hours of snow, 25°F throughout, nearly saturated
    records = []
    cum = 0.0
    for fxx in range(1, 25):
        cum += 1.0  # 1 mm liquid / hour
        records.append({
            "station_id": "IND",
            "init_datetime": "2026-11-01T06:00:00+00:00",
            "fxx": fxx,
            "variable": "APCP_srf",
            "value": cum,
        })
        temp_k = (25.0 - 32.0) * 5 / 9 + 273.15
        dpt_k  = (24.0 - 32.0) * 5 / 9 + 273.15
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "TMP_2m", "value": temp_k})
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "DPT_2m", "value": dpt_k})
    daily = daily_snowfall_in(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    total_snow = sum(b["snow_in"] for b in daily[key].values())
    # 24 * 1mm = 24 mm liquid = 0.945" liquid; SLR at 25°F = 12 + 7/3 ≈ 14.3
    # Snow ≈ 0.945" * 14.3 ≈ 13.5"
    assert 10.0 < total_snow < 17.0


def test_daily_snowfall_mixed_day_half_weighted():
    # Cold but dry → MIXED → half-weight snow accumulation
    records = []
    cum = 0.0
    for fxx in range(1, 25):
        cum += 1.0
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "APCP_srf", "value": cum})
        temp_k = (25.0 - 32.0) * 5 / 9 + 273.15
        dpt_k  = (18.0 - 32.0) * 5 / 9 + 273.15  # dp depression 7°F >> 2°F → MIXED
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "TMP_2m", "value": temp_k})
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "DPT_2m", "value": dpt_k})
    daily = daily_snowfall_in(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    total_snow = sum(b["snow_in"] for b in daily[key].values())
    # Same as pure-snow scenario but half-weighted — expect 6-9"
    assert 4.0 < total_snow < 9.0


def test_daily_snowfall_type_fractions_sum_to_one():
    # A day with mixed precip types should have fractions that add to 1
    records = []
    cum = 0.0
    for fxx in range(1, 25):
        cum += 0.5
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "APCP_srf", "value": cum})
        # Alternate warm and cold
        t_f = 40.0 if fxx % 2 == 0 else 25.0
        d_f = t_f - 1.0
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "TMP_2m",
                        "value": (t_f - 32.0) * 5 / 9 + 273.15})
        records.append({"station_id": "IND", "init_datetime": "2026-11-01T06:00:00+00:00",
                        "fxx": fxx, "variable": "DPT_2m",
                        "value": (d_f - 32.0) * 5 / 9 + 273.15})
    daily = daily_snowfall_in(records)
    key = ("IND", "2026-11-01T06:00:00+00:00")
    for b in daily[key].values():
        total_fraction = b["rain_fraction"] + b["snow_fraction"] + b["mixed_fraction"]
        assert abs(total_fraction - 1.0) < 1e-3

"""Tests for the prospective-forecast valid-period architecture."""

from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from prospective_forecasts import (
    define_horizons, latest_cycle_covering,
    accumulate_over_period, PUBLICATION_LAG, CYCLE_INTERVAL,
    MODEL_MAX_FXX, BLEND_MODELS,
)

ET = ZoneInfo("America/Indiana/Indianapolis")


def test_horizons_include_all_mandated_names():
    """Directive mandates these horizons."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    names = {h.name for h in define_horizons(now)}
    mandatory = {"next_1h", "next_3h", "next_6h", "next_12h",
                  "remaining_today", "overnight", "tomorrow"}
    for n in mandatory:
        assert n in names, f"missing mandated horizon: {n}"
    # Plus day_plus_2 .. day_plus_10
    for i in range(2, 11):
        assert f"day_plus_{i}" in names


def test_horizons_all_prospective():
    """Every horizon's valid_start must be >= issuance time."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    horizons = define_horizons(now)
    for h in horizons:
        assert h.valid_start >= now, f"{h.name} starts BEFORE issuance"
        assert h.valid_end > h.valid_start, f"{h.name} has zero-period"


def test_next_1h_spans_exactly_one_hour():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    h = [x for x in define_horizons(now) if x.name == "next_1h"][0]
    assert h.period_hours() == 1.0


def test_tomorrow_spans_24h():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    h = [x for x in define_horizons(now) if x.name == "tomorrow"][0]
    # Could be 23 or 25 across DST boundaries; usually exactly 24
    assert 23 <= h.period_hours() <= 25


def test_day_plus_horizons_all_24h():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    for h in define_horizons(now):
        if h.name.startswith("day_plus_"):
            assert 23 <= h.period_hours() <= 25


def test_latest_cycle_covers_12h_ahead_easily():
    """HRRR cycle at now-2h has ~46h of fxx left — easily covers 12h."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(hours=12)
    cycle = latest_cycle_covering("hrrr", target, now)
    assert cycle is not None
    # Cycle age must be >= publication lag
    age_h = (now - cycle).total_seconds() / 3600
    assert age_h >= PUBLICATION_LAG["hrrr"]


def test_latest_cycle_returns_none_when_valid_end_unreachable():
    """HRRR max_fxx=48, so can't cover 100h ahead."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(hours=100)
    cycle = latest_cycle_covering("hrrr", target, now)
    assert cycle is None


def test_gefs_mean_covers_10_day_horizon():
    """GEFS max_fxx=240 should cover 10 days ahead."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(days=9)
    cycle = latest_cycle_covering("gefs_mean", target, now)
    assert cycle is not None


def test_accumulate_over_period_right_open_left_closed():
    """Hourly series values are hour-ENDING; include when valid ∈ (start, end]."""
    base = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    series = {
        base:                                  0.01,  # 12:00
        base + timedelta(hours=1):             0.02,  # 13:00
        base + timedelta(hours=2):             0.03,  # 14:00
        base + timedelta(hours=3):             0.04,  # 15:00
    }
    # (12:00, 14:00] → include 13:00 and 14:00 = 0.02 + 0.03 = 0.05
    total = accumulate_over_period(series, base, base + timedelta(hours=2))
    assert abs(total - 0.05) < 1e-9


def test_blend_models_contract():
    assert BLEND_MODELS == ("hrrr", "gfs", "gefs_mean")
    assert "bam" not in BLEND_MODELS
    assert "nws" not in BLEND_MODELS
    assert "nbm" not in BLEND_MODELS


def test_model_max_fxx_horizons_sane():
    assert MODEL_MAX_FXX["hrrr"] >= 24
    assert MODEL_MAX_FXX["gfs"] >= 72
    assert MODEL_MAX_FXX["gefs_mean"] >= 240

"""Tests for the target-day-first cycle selection logic."""

from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from fetch_experimental_precip import (
    _target_day_candidates, _cycle_for_target,
    _is_cycle_published, PUBLICATION_LAG, STALE_AGE_HOURS,
    TARGET_CYCLE_UTC_HOUR,
)

ET = ZoneInfo("America/Indiana/Indianapolis")


def test_target_cycle_hour_is_06z():
    """Contract: 06Z UTC cycle covers 22 hours of ET-day at lead 0."""
    assert TARGET_CYCLE_UTC_HOUR == 6


def test_publication_lag_hierarchy():
    assert PUBLICATION_LAG["hrrr"] < PUBLICATION_LAG["gfs"]
    assert PUBLICATION_LAG["gfs"] < PUBLICATION_LAG["gefs_mean"]


def test_stale_age_is_48h():
    assert STALE_AGE_HOURS == 48


def test_target_day_candidates_descending_from_today():
    now = datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc)  # 9:30 AM ET
    cands = _target_day_candidates(now, max_candidates=3)
    assert len(cands) == 3
    # Today ET on 12-16 UTC 14:30 → 12-16 ET → 12-16, 12-15, 12-14
    assert cands[0].date().isoformat() == "2026-12-16"
    assert cands[1].date().isoformat() == "2026-12-15"
    assert cands[2].date().isoformat() == "2026-12-14"


def test_target_day_candidates_before_midnight_et():
    # UTC 02:00 on 12-16 = 21:00 ET on 12-15; today ET is 12-15
    now = datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)
    cands = _target_day_candidates(now, max_candidates=2)
    assert cands[0].date().isoformat() == "2026-12-15"
    assert cands[1].date().isoformat() == "2026-12-14"


def test_cycle_for_target_is_06z_utc():
    target = datetime(2026, 12, 15, 0, 0, tzinfo=ET)
    cycle = _cycle_for_target("hrrr", target)
    assert cycle.hour == 6
    assert cycle.tzinfo == timezone.utc


def test_cycle_for_target_hrrr_vs_gfs_matches():
    """All three models use the same 06Z cycle anchor."""
    target = datetime(2026, 12, 15, 0, 0, tzinfo=ET)
    h = _cycle_for_target("hrrr", target)
    g = _cycle_for_target("gfs", target)
    e = _cycle_for_target("gefs_mean", target)
    assert h == g == e


def test_cycle_published_too_young_rejected():
    cycle = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)
    # Before the lag has elapsed
    too_soon = cycle + timedelta(hours=0.5)
    # HRRR lag is 1h; 0.5h is too soon
    assert not _is_cycle_published("hrrr", cycle, too_soon)


def test_cycle_published_after_lag_accepted():
    cycle = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)
    after = cycle + timedelta(hours=8)
    # All three lags are < 8h, so cycle should be accepted
    for model in ("hrrr", "gfs", "gefs_mean"):
        assert _is_cycle_published(model, cycle, after)


def test_cycle_stale_rejected():
    cycle = datetime(2026, 12, 14, 6, 0, tzinfo=timezone.utc)
    now = datetime(2026, 12, 16, 15, 0, tzinfo=timezone.utc)  # age 57h > 48
    assert not _is_cycle_published("hrrr", cycle, now)

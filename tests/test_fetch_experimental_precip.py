"""Tests for the latest-available-cycle selection logic."""

from datetime import datetime, timezone, timedelta

from fetch_experimental_precip import (
    _candidate_cycles, PUBLICATION_LAG, CYCLE_INTERVAL, STALE_AGE_HOURS,
)


def test_candidate_cycles_descending_order():
    now = datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc)
    cands = _candidate_cycles("hrrr", now, max_candidates=4)
    # Each candidate is strictly older than the previous
    for i in range(1, len(cands)):
        assert cands[i] < cands[i - 1]


def test_candidate_cycles_hrrr_most_recent_within_lag():
    # HRRR lag is ~1h. At 14:30, latest plausible is 13Z.
    now = datetime(2026, 12, 16, 14, 30, tzinfo=timezone.utc)
    cands = _candidate_cycles("hrrr", now)
    assert cands[0] == datetime(2026, 12, 16, 13, 0, tzinfo=timezone.utc)
    # Second-latest candidate is 12Z (interval=1h)
    assert cands[1] == datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


def test_candidate_cycles_gfs_aligned_to_6h():
    # GFS cycles: 00, 06, 12, 18. Lag ~4h. At 10 UTC, latest plausible
    # publication time is ~6Z (6+4=10). So cycle 06Z.
    now = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    cands = _candidate_cycles("gfs", now)
    assert cands[0] == datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)
    # Second candidate 6 hours earlier
    assert cands[1] == datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)


def test_candidate_cycles_gfs_aligned_overnight():
    # At 03 UTC, latest plausible GFS is yesterday 18Z (publication 22Z
    # yesterday).
    now = datetime(2026, 12, 16, 3, 0, tzinfo=timezone.utc)
    cands = _candidate_cycles("gfs", now)
    expected_latest = datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc)
    assert cands[0] == expected_latest


def test_candidate_cycles_gefs_mean_lag_7h():
    # GEFS lag is ~7h. At 11 UTC, latest plausible is the cycle
    # published by 04Z, which is cycle 22Z yesterday (since GEFS
    # intervals are 6h: 00, 06, 12, 18). 04-7 = -3 → yesterday 18Z
    # is the one whose publication time (18+7=01Z today) is before 11Z.
    now = datetime(2026, 12, 16, 11, 0, tzinfo=timezone.utc)
    cands = _candidate_cycles("gefs_mean", now)
    # latest plausible cycle time: 11 - 7 = 4 UTC, floored to interval 6 → 0 UTC
    assert cands[0] == datetime(2026, 12, 16, 0, 0, tzinfo=timezone.utc)


def test_stale_age_threshold_is_24_hours():
    # Codified contract
    assert STALE_AGE_HOURS == 24


def test_publication_lag_hierarchy():
    # HRRR < GFS < GEFS_mean (observationally-driven ordering)
    assert PUBLICATION_LAG["hrrr"] < PUBLICATION_LAG["gfs"]
    assert PUBLICATION_LAG["gfs"] < PUBLICATION_LAG["gefs_mean"]


def test_cycle_interval_contract():
    assert CYCLE_INTERVAL["hrrr"] == 1
    assert CYCLE_INTERVAL["gfs"] == 6
    assert CYCLE_INTERVAL["gefs_mean"] == 6

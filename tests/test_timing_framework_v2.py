"""Regression tests for backtest/timing_framework_v2.py."""
from __future__ import annotations

import pytest

from backtest.timing_framework_v2 import (
    match_by_onset_displacement,
    DISPLACEMENT_TOLERANCES_H,
)


def test_match_by_onset_within_tolerance_counts_as_match():
    f = [{"onset": 5, "ending": 7, "duration_h": 2}]
    o = [{"onset": 6, "ending": 8, "duration_h": 2}]
    r = match_by_onset_displacement(f, o, tol_h=2)
    assert len(r["matches"]) == 1
    assert r["matches"][0]["onset_err_h"] == -1
    assert r["missed"] == 0
    assert r["false_alarms"] == 0


def test_match_by_onset_exceeds_tolerance_becomes_miss_and_fa():
    f = [{"onset": 5, "ending": 7, "duration_h": 2}]
    o = [{"onset": 10, "ending": 12, "duration_h": 2}]
    r = match_by_onset_displacement(f, o, tol_h=2)
    assert len(r["matches"]) == 0
    assert r["missed"] == 1
    assert r["false_alarms"] == 1


def test_match_by_onset_no_temporal_overlap_still_matches_if_close():
    """A 1-hour forecast at hour 5 and 1-hour obs at hour 6: no
    overlap (overlap=0) but onset diff=1h → matches at tol=1."""
    f = [{"onset": 5, "ending": 6, "duration_h": 1}]
    o = [{"onset": 6, "ending": 7, "duration_h": 1}]
    r = match_by_onset_displacement(f, o, tol_h=1)
    assert len(r["matches"]) == 1


def test_match_by_onset_zero_events_both_sides_returns_none_matched():
    r = match_by_onset_displacement([], [], tol_h=2)
    assert r["matches"] == []
    assert r["missed"] == 0
    assert r["false_alarms"] == 0


def test_match_by_onset_zero_fcst_gives_full_miss():
    o = [{"onset": 5, "ending": 7, "duration_h": 2}]
    r = match_by_onset_displacement([], o, tol_h=2)
    assert r["missed"] == 1
    assert r["false_alarms"] == 0


def test_match_by_onset_zero_obs_gives_full_fa():
    f = [{"onset": 5, "ending": 7, "duration_h": 2}]
    r = match_by_onset_displacement(f, [], tol_h=2)
    assert r["missed"] == 0
    assert r["false_alarms"] == 1


def test_displacement_tolerances_covers_1_to_4h():
    for tol in (1, 2, 3, 4):
        assert tol in DISPLACEMENT_TOLERANCES_H


def test_match_by_onset_greedy_picks_closest_first():
    """When multiple obs candidates, pick the closest onset."""
    f = [{"onset": 5, "ending": 7, "duration_h": 2}]
    o = [{"onset": 8, "ending": 10, "duration_h": 2},
          {"onset": 6, "ending": 8, "duration_h": 2}]
    r = match_by_onset_displacement(f, o, tol_h=3)
    assert len(r["matches"]) == 1
    # Should pick o[1] (onset=6, closer to 5)
    assert r["matches"][0]["onset_err_h"] == -1

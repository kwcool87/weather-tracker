"""Regression tests for backtest/timing_framework.py."""
from __future__ import annotations

import pytest

from backtest.timing_framework import (
    detect_events,
    match_events,
    _overlap_hours,
    MATCHING_TOLERANCES,
    PRIMARY_TOLERANCE_NAME,
)
from backtest.precip_metrics import THRESHOLD_TRACE


def test_detect_events_empty_series():
    assert detect_events([0.0] * 24) == []


def test_detect_events_single_wet_hour():
    series = [0.0] * 8 + [0.02] + [0.0] * 15
    events = detect_events(series)
    assert len(events) == 1
    assert events[0]["onset"] == 8
    assert events[0]["ending"] == 9
    assert events[0]["duration_h"] == 1


def test_detect_events_multiple_runs():
    """Two separated wet runs → 2 events."""
    series = [0.0, 0.1, 0.1, 0.0, 0.0, 0.1, 0.1, 0.1, 0.0]
    events = detect_events(series)
    assert len(events) == 2
    assert events[0]["duration_h"] == 2
    assert events[1]["duration_h"] == 3


def test_detect_events_none_breaks_run():
    """A None hour terminates a run."""
    series = [0.0, 0.1, None, 0.1, 0.0]
    events = detect_events(series)
    # Single-hour event only; None breaks
    assert len(events) == 2
    assert events[0]["duration_h"] == 1
    assert events[1]["duration_h"] == 1


def test_overlap_hours_disjoint():
    assert _overlap_hours(0, 3, 5, 8) == 0


def test_overlap_hours_identical():
    assert _overlap_hours(0, 5, 0, 5) == 5


def test_overlap_hours_partial():
    assert _overlap_hours(0, 5, 3, 7) == 2


def test_match_events_perfect_overlap_counts_as_hit():
    f = [{"onset": 5, "ending": 8, "duration_h": 3}]
    o = [{"onset": 5, "ending": 8, "duration_h": 3}]
    r = match_events(f, o, overlap_frac=0.5)
    assert len(r["matches"]) == 1
    assert r["missed"] == 0
    assert r["false_alarms"] == 0
    assert r["matches"][0]["onset_err_h"] == 0


def test_match_events_shifted_forecast_counts_onset_err():
    """HRRR predicts hours 6-9, obs hours 5-8 → onset_err = +1h."""
    f = [{"onset": 6, "ending": 10, "duration_h": 4}]
    o = [{"onset": 5, "ending": 9, "duration_h": 4}]
    r = match_events(f, o, overlap_frac=0.5)
    assert len(r["matches"]) == 1
    assert r["matches"][0]["onset_err_h"] == +1
    assert r["matches"][0]["ending_err_h"] == +1


def test_match_events_no_overlap_becomes_miss_and_false_alarm():
    f = [{"onset": 5, "ending": 8, "duration_h": 3}]
    o = [{"onset": 12, "ending": 15, "duration_h": 3}]
    r = match_events(f, o, overlap_frac=0.5)
    assert len(r["matches"]) == 0
    assert r["missed"] == 1
    assert r["false_alarms"] == 1


def test_match_events_fraction_too_small_rejects():
    """Overlap exists but is less than overlap_frac * forecast_duration."""
    f = [{"onset": 5, "ending": 15, "duration_h": 10}]
    o = [{"onset": 13, "ending": 16, "duration_h": 3}]
    # overlap = 2h; need 10 * 0.5 = 5h → reject
    r = match_events(f, o, overlap_frac=0.5)
    assert len(r["matches"]) == 0
    assert r["missed"] == 1
    assert r["false_alarms"] == 1


def test_match_events_lenient_any_picks_any_overlap():
    """At overlap_frac=0.0 any 1+ hour overlap counts."""
    f = [{"onset": 5, "ending": 15, "duration_h": 10}]
    o = [{"onset": 13, "ending": 16, "duration_h": 3}]
    r = match_events(f, o, overlap_frac=0.0)
    assert len(r["matches"]) == 1


def test_matching_tolerances_covers_three_levels():
    names = [n for n, _ in MATCHING_TOLERANCES]
    for name in ("strict_half", "strict_third", "lenient_any"):
        assert name in names
    assert PRIMARY_TOLERANCE_NAME in names


def test_detect_events_threshold_argument():
    """Threshold controls where 'wet' starts."""
    series = [0.0, 0.005, 0.02, 0.0]
    # At THRESHOLD_TRACE=0.01, hour 2 is wet, hour 1 is dry
    events = detect_events(series, threshold=0.01)
    assert len(events) == 1
    assert events[0]["onset"] == 2
    # At threshold=0.001, hours 1-2 both wet
    events2 = detect_events(series, threshold=0.001)
    assert len(events2) == 1
    assert events2[0]["onset"] == 1
    assert events2[0]["ending"] == 3

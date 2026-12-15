"""
Regression tests for backtest/precip_events.py — detection + matching.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import precip_events as pe


# ───── detect_events ────────────────────────────────────────────────

def test_detect_single_event():
    hourly = [0.0, 0.0, 0.05, 0.1, 0.03, 0.0, 0.0]
    events = pe.detect_events(hourly, threshold=0.01)
    assert len(events) == 1
    e = events[0]
    assert e["onset"]    == 2
    assert e["ending"]   == 4
    assert e["duration"] == 3
    assert abs(e["total"] - 0.18) < 1e-9
    assert e["peak_hour"] == 3
    assert e["peak_intensity"] == 0.1


def test_detect_splits_events_at_dry_gap():
    hourly = [0.05, 0.1, 0.0, 0.0, 0.08, 0.02]   # 2-hour dry gap
    events = pe.detect_events(hourly, threshold=0.01, min_gap=1)
    assert len(events) == 2
    assert events[0]["onset"] == 0 and events[0]["ending"] == 1
    assert events[1]["onset"] == 4 and events[1]["ending"] == 5


def test_detect_extends_through_short_gap():
    hourly = [0.05, 0.0, 0.08, 0.02]    # 1-hour dry gap — extend
    events = pe.detect_events(hourly, threshold=0.01, min_gap=1)
    assert len(events) == 1
    e = events[0]
    assert e["onset"] == 0 and e["ending"] == 3


def test_detect_treats_none_as_break():
    """Unknown hours should not extend an event."""
    hourly = [0.05, 0.1, None, 0.08]
    events = pe.detect_events(hourly, threshold=0.01)
    assert len(events) == 2


def test_detect_threshold_strict():
    """Equal-to-threshold does NOT trigger."""
    hourly = [0.01, 0.01, 0.01]
    events = pe.detect_events(hourly, threshold=0.01)
    assert events == []


def test_detect_all_dry_returns_empty():
    assert pe.detect_events([0.0] * 24) == []


# ───── match_events ─────────────────────────────────────────────────

def test_match_single_pair_within_window():
    f = [{"onset": 10, "ending": 14, "duration": 5,
          "total": 0.3, "peak_hour": 12, "peak_intensity": 0.1}]
    o = [{"onset": 11, "ending": 13, "duration": 3,
          "total": 0.2, "peak_hour": 12, "peak_intensity": 0.08}]
    r = pe.match_events(f, o, max_offset_hours=6)
    assert len(r["matched"]) == 1
    m = r["matched"][0]
    assert m["onset_err"] == -1    # forecast 1 h early
    assert m["ending_err"] == 1
    assert m["duration_err"] == 2
    assert abs(m["total_err"] - 0.1) < 1e-9


def test_match_false_alarm_and_miss():
    f = [{"onset": 5, "ending": 7, "duration": 3,
          "total": 0.2, "peak_hour": 6, "peak_intensity": 0.1}]
    o = [{"onset": 20, "ending": 23, "duration": 4,
          "total": 0.3, "peak_hour": 21, "peak_intensity": 0.15}]
    r = pe.match_events(f, o, max_offset_hours=6)
    assert r["matched"] == []
    assert len(r["false_alarms"]) == 1
    assert len(r["missed_events"]) == 1


def test_match_pairs_closest_first():
    """When two forecast events are within window of one observed, the
    closer onset should win."""
    f = [
        {"onset": 10, "ending": 12, "duration": 3,
         "total": 0.1, "peak_hour": 11, "peak_intensity": 0.05},
        {"onset": 13, "ending": 15, "duration": 3,
         "total": 0.2, "peak_hour": 14, "peak_intensity": 0.1},
    ]
    o = [{"onset": 14, "ending": 16, "duration": 3,
          "total": 0.15, "peak_hour": 15, "peak_intensity": 0.08}]
    r = pe.match_events(f, o, max_offset_hours=6)
    # Observed onset 14 is closer to forecast 13 than to 10 → pair with 13
    assert len(r["matched"]) == 1
    assert r["matched"][0]["forecast"]["onset"] == 13
    # The onset=10 event is a false alarm
    assert len(r["false_alarms"]) == 1
    assert r["false_alarms"][0]["onset"] == 10


def test_summarise_matches_combines_days():
    all_m = [
        {"matched": [{"onset_err": 1, "ending_err": 0, "duration_err": -1,
                       "total_err": 0.05, "peak_err": 0.02}],
         "false_alarms": [], "missed_events": []},
        {"matched": [],
         "false_alarms": [{"onset": 5}], "missed_events": [{"onset": 10}]},
    ]
    s = pe.summarise_matches(all_m)
    assert s["n_matched"] == 1
    assert s["n_false_alarms"] == 1
    assert s["n_missed"] == 1
    assert s["pod_events"] == 1 / 2    # 1 matched out of (1 matched + 1 missed)
    assert s["far_events"] == 1 / 2
    assert s["csi_events"] == 1 / (1 + 1 + 1)
    assert s["mean_abs_onset_err_hr"] == 1

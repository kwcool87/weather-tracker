"""Tests for backtest/dry_windows.py."""

from backtest.dry_windows import (
    detect_dry_windows, match_dry_windows,
    pod, far, csi, _overlap_hours,
)


def test_detect_dry_all_dry_one_big_window():
    # 24 dry hours
    hourly = [0.0] * 24
    wins = detect_dry_windows(hourly)
    assert len(wins) == 1
    assert wins[0] == {"start_h": 0, "end_h": 23, "duration_h": 24}


def test_detect_dry_all_wet_no_windows():
    hourly = [0.1] * 24
    assert detect_dry_windows(hourly) == []


def test_detect_dry_split_by_rain_burst():
    # Dry 0-5, rain 6-8, dry 9-23
    hourly = [0.0] * 24
    for h in (6, 7, 8):
        hourly[h] = 0.1
    wins = detect_dry_windows(hourly)
    assert len(wins) == 2
    assert wins[0]["start_h"] == 0 and wins[0]["end_h"] == 5
    assert wins[0]["duration_h"] == 6
    assert wins[1]["start_h"] == 9 and wins[1]["end_h"] == 23
    assert wins[1]["duration_h"] == 15


def test_detect_dry_none_values_break_run():
    # A None in the middle breaks a would-be long dry window
    hourly = [0.0] * 24
    hourly[12] = None
    wins = detect_dry_windows(hourly)
    assert len(wins) == 2
    assert wins[0]["duration_h"] == 12
    assert wins[1]["duration_h"] == 11


def test_overlap_hours_inclusive_endpoints():
    # [0, 5] overlaps [3, 8] by 3 hours (3, 4, 5)
    assert _overlap_hours(0, 5, 3, 8) == 3
    assert _overlap_hours(5, 10, 0, 3) == 0  # disjoint
    assert _overlap_hours(0, 5, 0, 5) == 6   # identical


def test_match_hit_overlap_fraction():
    f = [{"start_h": 0, "end_h": 9, "duration_h": 10}]
    # Observed window overlaps forecast by 7 hours (0..6)
    o = [{"start_h": 0, "end_h": 6, "duration_h": 7}]
    # 7/10 overlap = 0.7 >= 0.5 → hit
    res = match_dry_windows(f, o, min_window_h=4, overlap_frac=0.5)
    assert res["hits"] == 1
    assert res["false_alarms"] == 0
    assert res["misses"] == 0


def test_match_false_alarm_insufficient_overlap():
    f = [{"start_h": 0, "end_h": 9, "duration_h": 10}]
    o = [{"start_h": 8, "end_h": 11, "duration_h": 4}]  # overlap 2h / 10 = 0.2
    res = match_dry_windows(f, o, min_window_h=4, overlap_frac=0.5)
    assert res["hits"] == 0
    assert res["false_alarms"] == 1
    # Observed window not matched → counts as miss
    assert res["misses"] == 1


def test_match_filters_by_min_window_duration():
    # 3-hour forecast window shouldn't be scored at min_window_h=4
    f = [{"start_h": 0, "end_h": 2, "duration_h": 3}]
    o = [{"start_h": 0, "end_h": 2, "duration_h": 3}]
    res = match_dry_windows(f, o, min_window_h=4, overlap_frac=0.5)
    assert res["hits"] == 0
    assert res["false_alarms"] == 0
    assert res["misses"] == 0


def test_match_multiple_windows_greedy():
    f = [
        {"start_h": 0, "end_h": 5, "duration_h": 6},
        {"start_h": 15, "end_h": 23, "duration_h": 9},
    ]
    o = [
        {"start_h": 0, "end_h": 5, "duration_h": 6},
        {"start_h": 15, "end_h": 20, "duration_h": 6},
    ]
    res = match_dry_windows(f, o, min_window_h=4, overlap_frac=0.5)
    assert res["hits"] == 2
    assert res["false_alarms"] == 0
    assert res["misses"] == 0


def test_contingency_metrics():
    # 10 hits, 3 FA, 2 miss
    assert abs(pod(10, 2) - 10 / 12) < 1e-9
    assert abs(far(10, 3) - 3 / 13) < 1e-9
    assert abs(csi(10, 2, 3) - 10 / 15) < 1e-9
    # Zero-denominator safety
    assert pod(0, 0) == 0.0
    assert far(0, 0) == 0.0
    assert csi(0, 0, 0) == 0.0

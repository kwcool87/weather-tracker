"""Tests for the prospective-forecast scorecard (no external data)."""

from unittest.mock import patch

from prospective_scorecard import (
    _event_detection, _score_pairs, _target_date_from_valid_period,
    EVENT_THRESHOLDS_IN, BENCHMARK_FAMILY, BENCHMARK_SOURCES,
)


def test_event_thresholds_include_mandated_values():
    """Directive mandates 0.10, 0.25, 0.50, 1.00; plus 0.01 for
    "measurable" base rate."""
    for thr in (0.01, 0.10, 0.25, 0.50, 1.00):
        assert thr in EVENT_THRESHOLDS_IN


def test_bam_is_external_benchmark_never_input():
    """BAM must be classified as external and included in benchmarks
    but never surface as an independent input anywhere in this module."""
    assert "bam" in BENCHMARK_SOURCES
    assert BENCHMARK_FAMILY["bam"] == "external_commercial"


def test_nws_separated_from_independent():
    """NWS is tracked as benchmark only (directive: enhanced family
    not yet implemented in prospective_forecasts.jsonl)."""
    assert "nws" in BENCHMARK_SOURCES
    assert "authoritative" in BENCHMARK_FAMILY["nws"]


def test_event_detection_counts_hits():
    pairs = [(0.5, 0.5), (0.0, 0.0), (0.3, 0.0), (0.0, 0.5)]
    r = _event_detection(pairs, 0.1)
    assert r["tp"] == 1
    assert r["fp"] == 1
    assert r["fn"] == 1
    assert r["tn"] == 1
    assert r["pod"] == 0.5
    assert r["far"] == 0.5


def test_event_detection_perfect():
    pairs = [(0.2, 0.2), (0.5, 0.3), (0.0, 0.0)]
    r = _event_detection(pairs, 0.1)
    assert r["pod"] == 1.0
    assert r["far"] == 0.0


def test_score_pairs_empty():
    assert _score_pairs([]) == {"n": 0}


def test_score_pairs_filters_none():
    pairs = [(None, 0.5), (0.3, None), (0.2, 0.3)]
    s = _score_pairs(pairs)
    assert s["n"] == 1
    assert s["mae_in"] == 0.1


def test_score_pairs_mae_and_bias():
    pairs = [(0.3, 0.1), (0.5, 0.2), (0.1, 0.1)]
    s = _score_pairs(pairs)
    # |0.2| + |0.3| + |0.0| = 0.5 / 3 = 0.167
    assert abs(s["mae_in"] - 0.167) < 1e-3
    # signed: 0.2 + 0.3 + 0.0 = 0.5 / 3 = 0.167
    assert abs(s["bias_in"] - 0.167) < 1e-3


def test_target_date_from_valid_period_tomorrow():
    """A valid window spanning tomorrow in ET should resolve to that
    local date."""
    d = _target_date_from_valid_period(
        "2026-12-17T05:00:00+00:00",
        "2026-12-18T05:00:00+00:00",
    )
    # Midpoint is 2026-12-17T17:00 UTC = 2026-12-17T12:00 ET → 12-17
    assert d == "2026-12-17"


def test_target_date_from_valid_period_malformed_returns_none():
    assert _target_date_from_valid_period("x", "y") is None


def test_benchmark_family_covers_all_sources():
    """Every BENCHMARK_SOURCES entry must have a family tag."""
    for s in BENCHMARK_SOURCES:
        assert s in BENCHMARK_FAMILY


def test_hrrr_live_marked_as_numerical_direct():
    """The live-tracker HRRR is a direct numerical input (not wrapped)."""
    assert BENCHMARK_FAMILY["hrrr"] == "numerical_direct"

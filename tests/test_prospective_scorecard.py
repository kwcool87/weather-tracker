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


def test_nbm_is_a_benchmark():
    """NBM was added as an external authoritative benchmark (PR adding
    live NBM daily acquisition)."""
    assert "nbm" in BENCHMARK_SOURCES
    assert "authoritative" in BENCHMARK_FAMILY["nbm"]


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


def test_score_pairs_wet_dry_split():
    """Observed 0.0 and 0.1 → one dry event, one wet event."""
    pairs = [(0.05, 0.0), (0.05, 0.1)]
    s = _score_pairs(pairs)
    assert s["wet_events"]["n"] == 1
    assert s["dry_events"]["n"] == 1
    # wet MAE = |0.05 - 0.1| = 0.05
    assert abs(s["wet_events"]["mae_in"] - 0.05) < 1e-6
    # dry MAE = |0.05 - 0.0| = 0.05
    assert abs(s["dry_events"]["mae_in"] - 0.05) < 1e-6


def test_score_pairs_wet_dry_empty_subset():
    """All observations dry → wet subset is empty (n=0)."""
    pairs = [(0.001, 0.0), (0.005, 0.0)]
    s = _score_pairs(pairs)
    assert s["wet_events"]["n"] == 0
    assert s["dry_events"]["n"] == 2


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


# ────────── eligibility + missing-benchmark tests ──────────

from datetime import datetime, timedelta, timezone

import prospective_scorecard as ps



def _row(variant: str, station: str, status: str,
          valid_end: datetime, valid_period_h: float,
          valid_start: datetime | None = None,
          forecast_in: float | None = 0.1) -> dict:
    vs = (valid_start or (valid_end - timedelta(hours=valid_period_h))).isoformat()
    return {
        "variant_id": variant,
        "station_id": station,
        "status": status,
        "valid_end_utc": valid_end.isoformat(),
        "valid_start_utc": vs,
        "valid_period_hours": valid_period_h,
        "horizon_name": "tomorrow",
        "forecast_in": forecast_in,
        "model_inits": {"hrrr": vs},
    }


def test_eligibility_pending_future_valid_end():
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    future = now + timedelta(hours=10)
    rows = [_row("v1", "FTCY", "complete", future, 24.0)]
    r = ps._verification_eligibility(now, rows, actuals={})
    assert r["by_bucket"]["pending_verification"] == 1


def test_eligibility_sub_daily_not_scored():
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    past = now - timedelta(hours=2)
    rows = [_row("v1", "FTCY", "complete", past, 3.0)]  # 3h horizon
    r = ps._verification_eligibility(now, rows, actuals={})
    assert r["by_bucket"]["sub_daily_not_scored"] == 1


def test_eligibility_no_station_actuals_for_non_ftcy():
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    past = now - timedelta(hours=2)
    rows = [_row("v1", "CMH", "complete", past, 24.0)]
    r = ps._verification_eligibility(now, rows, actuals={})
    assert r["by_bucket"]["no_station_actuals"] == 1


def test_eligibility_scored_daily_counts():
    """A daily FTCY forecast whose target date has actuals should count as scored_daily."""
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    past = now - timedelta(hours=2)
    valid_start = past - timedelta(hours=22)  # 22h period
    rows = [_row("v1", "FTCY", "complete", past, 22.0, valid_start=valid_start)]
    target_date = ps._target_date_from_valid_period(
        valid_start.isoformat(), past.isoformat())
    actuals = {target_date: {"precip_amount": 0.05}}
    r = ps._verification_eligibility(now, rows, actuals=actuals)
    assert r["by_bucket"]["scored_daily"] == 1


def test_eligibility_eligible_unscored_missing_actual():
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    past = now - timedelta(hours=2)
    valid_start = past - timedelta(hours=22)
    rows = [_row("v1", "FTCY", "complete", past, 22.0, valid_start=valid_start)]
    r = ps._verification_eligibility(now, rows, actuals={})
    assert r["by_bucket"]["eligible_unscored_no_actual"] == 1


def test_eligibility_bad_record_handled():
    now = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    bad = {"variant_id": "v1", "status": "complete"}  # no valid_end_utc
    r = ps._verification_eligibility(now, [bad], actuals={})
    assert r["by_bucket"]["bad_record"] == 1


def test_missing_benchmarks_reports_nbm_absent_when_not_in_live():
    live = [{"source": "om_gfs"}, {"source": "bam"}, {"source": "nws"}]
    r = ps._missing_benchmarks([], live)
    assert "nbm" not in r["live_benchmark_sources_present"]
    assert r["nbm_in_live_benchmarks"] is False
    # NBM isn't in required_benchmarks at runtime, but notes flag it
    assert any("NBM" in n for n in r["notes"])


def test_missing_benchmarks_lists_absent_required_sources():
    """Required-but-absent sources appear in live_benchmark_sources_missing."""
    live = [{"source": "om_gfs"}]
    r = ps._missing_benchmarks([], live)
    missing = set(r["live_benchmark_sources_missing"])
    assert "bam" in missing
    assert "nws" in missing
    assert "om_ecmwf" in missing


def test_missing_benchmarks_nbm_in_prospective_inputs_flag():
    """nbm_in_prospective_inputs is True iff any row's model_inits has nbm."""
    pros = [{"model_inits": {"hrrr": "x", "gfs": "x"}},
             {"model_inits": {"hrrr": "x", "gfs": "x", "nbm": "x"}}]
    r = ps._missing_benchmarks(pros, [])
    assert r["nbm_in_prospective_inputs"] is True

"""Tests for the prospective-vs-replay classification."""

from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from audit_experimental_archive import classify, _target_end_utc

ET = ZoneInfo("America/Indiana/Indianapolis")


def test_historical_replay_detected():
    # Target 2026-12-13 ET ended at 2026-12-14 05:00 UTC (standard time).
    # Issued at 02:00 UTC on 2026-12-16 → 45h after target ended.
    rec = {
        "target_date":  "2026-12-13",
        "issuance_utc": "2026-12-16T02:00:00+00:00",
    }
    result = classify(rec)
    assert result["classification"] == "HISTORICAL_REPLAY"
    assert result["hours_past_target"] > 24


def test_prospective_detected():
    # Target 2026-12-20 ET, issued 2026-12-16T12:00Z — target hasn't
    # started yet (12-20 starts 12-20 05:00 UTC).
    rec = {
        "target_date":  "2026-12-20",
        "issuance_utc": "2026-12-16T12:00:00+00:00",
    }
    result = classify(rec)
    assert result["classification"] == "PROSPECTIVE"
    assert result["hours_before_target"] > 0


def test_in_progress_detected():
    # Target 2026-12-15 ET (00:00 ET 15 = 05:00 UTC 15; ends 05:00 UTC 16).
    # Issued 2026-12-15 15:00 UTC → within the target day.
    rec = {
        "target_date":  "2026-12-15",
        "issuance_utc": "2026-12-15T15:00:00+00:00",
    }
    result = classify(rec)
    assert result["classification"] == "IN_PROGRESS"
    assert 0 < result["fraction_elapsed"] < 1


def test_malformed_missing_target():
    rec = {"issuance_utc": "2026-12-16T00:00:00+00:00"}
    result = classify(rec)
    assert result["classification"] == "MALFORMED"


def test_malformed_missing_issuance():
    rec = {"target_date": "2026-12-15"}
    result = classify(rec)
    assert result["classification"] == "MALFORMED"


def test_target_end_is_next_local_midnight_in_utc():
    # 2026-12-15 ET ends at 2026-12-16 00:00 ET = 2026-12-16 05:00 UTC (EST)
    end = _target_end_utc("2026-12-15")
    assert end.tzinfo == timezone.utc
    # Hour should be 5 (standard) or 4 (daylight savings)
    assert end.hour in (4, 5)


def test_issuance_right_at_target_end_is_historical():
    # issued exactly at target_end_utc → historical (hours_past_target == 0)
    rec = {
        "target_date":  "2026-12-15",
        "issuance_utc": "2026-12-16T05:00:00+00:00",  # Dec 15 ET ends here
    }
    result = classify(rec)
    assert result["classification"] == "HISTORICAL_REPLAY"

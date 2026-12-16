"""Tests for iem_asos_hourly.py — pure logic, no HTTP calls."""

import csv
import io
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

from backtest.iem_asos_hourly import (
    STATION_TO_ICAO, fetch_asos_hourly, acquire_iem_hourly,
)


def _mock_response(csv_text: str):
    m = MagicMock()
    m.text = csv_text
    m.raise_for_status.return_value = None
    return m


def test_icao_map_has_expected_stations():
    assert STATION_TO_ICAO["IND"]  == "KIND"
    assert STATION_TO_ICAO["CMH"]  == "KCMH"
    assert STATION_TO_ICAO["DAY"]  == "KDAY"
    assert STATION_TO_ICAO["SPI"]  == "KSPI"
    # FTCY has no ASOS; flagged as None explicitly
    assert STATION_TO_ICAO["FTCY"] is None


def test_parse_valid_csv_rows():
    csv_text = (
        "station,valid,p01i\n"
        "KIND,2026-11-01 00:00,0.00\n"
        "KIND,2026-11-01 01:00,0.03\n"
        "KIND,2026-11-01 02:00,M\n"
        "KIND,2026-11-01 03:00,T\n"
        "KIND,2026-11-01 04:00,\n"
    )
    with patch("backtest.iem_asos_hourly.requests.get",
                return_value=_mock_response(csv_text)):
        out = fetch_asos_hourly("KIND", "2026-11-01", "2026-11-01")
    # 5 distinct hours → 5 deduplicated records
    assert len(out) == 5
    assert out[0]["precip_in"] == 0.00
    assert out[1]["precip_in"] == 0.03
    assert out[2]["precip_in"] is None  # M (missing)
    assert out[3]["precip_in"] == 0.005  # T (trace)
    assert out[4]["precip_in"] is None  # empty
    # Timestamps must be dedupe-aligned to top-of-hour
    for r in out:
        assert r["valid_utc"].endswith(":00:00+00:00")


def test_dedup_multiple_metars_per_hour():
    """ASOS routinely issues multiple METARs per hour. Dedupe keeps one
    record per UTC hour, preserving the max-p01i observed."""
    csv_text = (
        "station,valid,p01i\n"
        "KIND,2026-11-01 00:05,0.00\n"
        "KIND,2026-11-01 00:20,0.00\n"
        "KIND,2026-11-01 00:54,0.03\n"  # routine METAR, hour-ending
        "KIND,2026-11-01 01:00,0.03\n"  # next hour
    )
    with patch("backtest.iem_asos_hourly.requests.get",
                return_value=_mock_response(csv_text)):
        out = fetch_asos_hourly("KIND", "2026-11-01", "2026-11-01")
    assert len(out) == 2
    # Hour 00: max p01i observed was 0.03
    assert out[0]["valid_utc"] == "2026-11-01T00:00:00+00:00"
    assert out[0]["precip_in"] == 0.03
    assert out[1]["valid_utc"] == "2026-11-01T01:00:00+00:00"
    assert out[1]["precip_in"] == 0.03


def test_valid_timestamps_are_iso_utc_aligned_to_hour():
    csv_text = "station,valid,p01i\nKIND,2026-11-01 12:30,0.00\n"
    with patch("backtest.iem_asos_hourly.requests.get",
                return_value=_mock_response(csv_text)):
        out = fetch_asos_hourly("KIND", "2026-11-01", "2026-11-01")
    assert len(out) == 1
    assert out[0]["valid_utc"].endswith("+00:00")
    # Dedupe aligns to top-of-hour (not :30)
    assert out[0]["valid_utc"] == "2026-11-01T12:00:00+00:00"


def test_acquire_skips_station_without_icao(tmp_path):
    """FTCY (no ASOS) must be skipped — not an error that halts others."""
    stations = [{"id": "FTCY"}, {"id": "IND"}]

    csv_text = "station,valid,p01i\nKIND,2026-11-01 00:00,0.00\n"
    def _side_effect(*a, **kw):
        return _mock_response(csv_text)

    with patch("backtest.iem_asos_hourly.requests.get", side_effect=_side_effect), \
         patch("backtest.iem_asos_hourly.IEM_DIR", tmp_path), \
         patch("backtest.iem_asos_hourly.time.sleep"):
        result = acquire_iem_hourly("2026-11-01", "2026-11-01", stations=stations)

    assert result["counts"]["IND"] >= 1
    assert result["counts"]["FTCY"] == 0
    assert any("FTCY" in e.get("station", "") for e in result["errors"])


def test_acquire_is_idempotent(tmp_path):
    """Re-calling must not duplicate per-hour records."""
    stations = [{"id": "IND"}]
    csv_text = ("station,valid,p01i\n"
                "KIND,2026-11-01 00:00,0.00\n"
                "KIND,2026-11-01 01:00,0.02\n")

    def _side_effect(*a, **kw):
        return _mock_response(csv_text)

    with patch("backtest.iem_asos_hourly.requests.get", side_effect=_side_effect), \
         patch("backtest.iem_asos_hourly.IEM_DIR", tmp_path), \
         patch("backtest.iem_asos_hourly.time.sleep"):
        r1 = acquire_iem_hourly("2026-11-01", "2026-11-01", stations=stations)
        r2 = acquire_iem_hourly("2026-11-01", "2026-11-01", stations=stations)
    assert r1["counts"]["IND"] == 2
    assert r2["counts"]["IND"] == 0  # already present
    # Archive has exactly 2 records
    path = tmp_path / "IND.jsonl"
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 2

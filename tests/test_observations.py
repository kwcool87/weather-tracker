"""
Regression tests for the IEM observations fetcher — behaviour that
does not require a live HTTP call.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import observations as obs


def test_plausibility_accepts_normal_high_temp():
    assert obs._plausible("high", 85.0)


def test_plausibility_rejects_implausible():
    assert not obs._plausible("high", 300.0)   # too hot
    assert not obs._plausible("low", -100.0)   # colder than ever observed on Earth
    assert not obs._plausible("precip_in", -1.0)  # negative precip
    assert not obs._plausible("sknt_max", 999.0)  # 999-knot wind


def test_plausibility_rejects_none():
    assert not obs._plausible("high", None)
    assert not obs._plausible("high", "N/A")


def test_fetch_station_day_returns_none_without_network():
    """FTCY (ZIP centroid, network=None) can't be queried."""
    s = {"id": "FTCY", "network": None, "lat": 0, "lon": 0, "role": "primary"}
    assert obs.fetch_station_day(s, "2026-06-01") is None


def test_fetch_station_day_handles_empty_response():
    s = {"id": "RID", "network": "IN_ASOS", "lat": 0, "lon": 0, "role": "x"}
    with patch.object(obs.requests, "get") as mock_get:
        mock_resp = Mock()
        mock_resp.json.return_value = {"data": []}
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        assert obs.fetch_station_day(s, "2026-06-01") is None


def test_fetch_station_day_shapes_record():
    s = {"id": "RID", "network": "IN_ASOS", "lat": 0, "lon": 0, "role": "x"}
    with patch.object(obs.requests, "get") as mock_get:
        mock_resp = Mock()
        mock_resp.json.return_value = {"data": [{
            "max_tmpf": 72.5, "min_tmpf": 48.2, "pday": 0.05,
            "min_dwpf": 40.0, "max_dwpf": 60.0, "max_sknt": 12.3,
        }]}
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        rec = obs.fetch_station_day(s, "2026-06-15")
        assert rec is not None
        assert rec["station_id"] == "RID"
        assert rec["date"] == "2026-06-15"
        assert rec["high"] == 72.5
        assert rec["low"] == 48.2
        assert rec["precip_in"] == 0.05
        assert "retrieved_at" in rec


def test_fetch_station_day_rejects_implausible_values():
    """Implausible values from IEM should become None, not crash."""
    s = {"id": "RID", "network": "IN_ASOS", "lat": 0, "lon": 0, "role": "x"}
    with patch.object(obs.requests, "get") as mock_get:
        mock_resp = Mock()
        mock_resp.json.return_value = {"data": [{
            "max_tmpf": 500.0,          # implausibly hot → None
            "min_tmpf": 50.0,            # OK
            "pday": -3.0,                # negative precip → None
        }]}
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp
        rec = obs.fetch_station_day(s, "2026-06-15")
        assert rec is not None
        assert rec["high"] is None
        assert rec["low"] == 50.0
        assert rec["precip_in"] is None


def test_existing_dates_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(obs, "OBS_DIR", tmp_path)
    recs = [{"station_id": "RID", "date": "2026-06-01", "high": 70, "low": 50},
            {"station_id": "RID", "date": "2026-06-02", "high": 72, "low": 48}]
    obs.write_records("RID", recs)
    got = obs.existing_dates("RID")
    assert got == {"2026-06-01", "2026-06-02"}


def test_acquire_skips_existing_dates(tmp_path, monkeypatch):
    """Resumability: dates already in store shouldn't be re-fetched."""
    monkeypatch.setattr(obs, "OBS_DIR", tmp_path)
    # Pre-seed one day with ALL fields populated so require_precip=True
    # considers it complete
    obs.write_records("RID", [{"station_id": "RID", "date": "2026-06-01",
                               "high": 70, "low": 50, "precip_in": 0.1}])
    calls = {"n": 0}

    def _mock_fetch(station, iso_date, timeout=20):
        calls["n"] += 1
        return {"station_id": station["id"], "network": station["network"],
                "date": iso_date, "high": 71, "low": 51, "precip_in": 0.2,
                "retrieved_at": "2026-12-14T00:00:00Z"}

    monkeypatch.setattr(obs, "fetch_station_day", _mock_fetch)
    r = obs.acquire("2026-06-01", "2026-06-03",
                    stations=[{"id": "RID", "network": "IN_ASOS",
                               "lat": 0, "lon": 0, "role": "x"}],
                    sleep_between=0)
    # 06-01 pre-seeded complete → skipped; 06-02, 06-03 → 2 fetches
    assert calls["n"] == 2
    assert r["counts"]["RID"] == 2
    assert r["skipped"] == 1


def test_acquire_refetches_days_missing_precip(tmp_path, monkeypatch):
    """New semantic: a stored record with precip_in=None is treated as incomplete."""
    monkeypatch.setattr(obs, "OBS_DIR", tmp_path)
    obs.write_records("RID", [{"station_id": "RID", "date": "2026-06-01",
                               "high": 70, "low": 50,
                               "precip_in": None}])     # missing precip
    calls = {"n": 0}

    def _mock_fetch(station, iso_date, timeout=20):
        calls["n"] += 1
        return {"station_id": station["id"], "network": station["network"],
                "date": iso_date, "high": 70, "low": 50,
                "precip_in": 0.25, "precip_source": "mrms",
                "retrieved_at": "2026-12-14T00:00:00Z"}

    monkeypatch.setattr(obs, "fetch_station_day", _mock_fetch)
    r = obs.acquire("2026-06-01", "2026-06-01",
                    stations=[{"id": "RID", "network": "IN_ASOS",
                               "lat": 40.0, "lon": -85.0, "role": "x"}],
                    sleep_between=0)
    assert calls["n"] == 1, "day with None precip should be re-fetched"

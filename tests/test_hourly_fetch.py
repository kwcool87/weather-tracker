"""Regression tests for hourly observation fetching (primarily the
Open-Meteo path), via dependency-injection of a stub `requests.get`.
"""

from unittest.mock import patch, MagicMock

from backtest.observations import (
    _fetch_hourly_openmeteo, _fetch_hourly_iem, fetch_hourly_mrms,
    MM_TO_IN,
)

STATION = {"id": "IND", "lat": 39.9, "lon": -84.9}


def _make_response(data):
    m = MagicMock()
    m.json.return_value = data
    m.raise_for_status.return_value = None
    return m


def test_fetch_hourly_openmeteo_returns_24_hours():
    hourly_mm = [0.0] * 24
    hourly_mm[6] = 1.0  # 1.0 mm at hour 6
    hourly_mm[12] = 0.5
    times = [f"2026-11-01T{h:02d}:00" for h in range(24)]
    data = {"hourly": {"time": times, "precipitation": hourly_mm}}
    with patch("backtest.observations.requests.get", return_value=_make_response(data)):
        out = _fetch_hourly_openmeteo(STATION, "2026-11-01")
    assert out is not None
    # All 24 hours kept — dry hours matter for event-boundary detection
    assert len(out) == 24
    hour6 = next(r for r in out if r["hour_utc"] == 6)
    # Values are rounded to 4 decimal places; 1.0mm = 0.0393... in ≈ 0.0394
    assert abs(hour6["precip_in"] - round(1.0 * MM_TO_IN, 4)) < 1e-9
    hour0 = next(r for r in out if r["hour_utc"] == 0)
    assert hour0["precip_in"] == 0.0


def test_fetch_hourly_openmeteo_tiny_precip_preserved():
    hourly_mm = [0.0] * 24
    hourly_mm[6] = 0.01  # tiny but non-zero
    times = [f"2026-11-01T{h:02d}:00" for h in range(24)]
    data = {"hourly": {"time": times, "precipitation": hourly_mm}}
    with patch("backtest.observations.requests.get", return_value=_make_response(data)):
        out = _fetch_hourly_openmeteo(STATION, "2026-11-01")
    assert out is not None
    # All 24 hours kept; hour 6 has the tiny value
    hour6 = next(r for r in out if r["hour_utc"] == 6)
    assert abs(hour6["precip_in"] - round(0.01 * MM_TO_IN, 4)) < 1e-9


def test_fetch_hourly_openmeteo_handles_missing_data():
    data = {"hourly": {"time": [], "precipitation": []}}
    with patch("backtest.observations.requests.get", return_value=_make_response(data)):
        out = _fetch_hourly_openmeteo(STATION, "2026-11-01")
    assert out is None


def test_fetch_hourly_openmeteo_requires_station_coords():
    bad = {"id": "???"}
    out = _fetch_hourly_openmeteo(bad, "2026-11-01")
    assert out is None


def test_fetch_hourly_openmeteo_handles_http_failure():
    with patch("backtest.observations.requests.get", side_effect=Exception("boom")):
        out = _fetch_hourly_openmeteo(STATION, "2026-11-01")
    assert out is None


def test_fetch_hourly_openmeteo_rejects_implausible_values():
    hourly_mm = [0.0] * 24
    hourly_mm[6] = 500.0  # 500 mm in one hour -> would be 19.68 in -> >10 filter
    times = [f"2026-11-01T{h:02d}:00" for h in range(24)]
    data = {"hourly": {"time": times, "precipitation": hourly_mm}}
    with patch("backtest.observations.requests.get", return_value=_make_response(data)):
        out = _fetch_hourly_openmeteo(STATION, "2026-11-01")
    # Should have skipped the implausible hour; 23 other hours kept
    assert out is not None
    assert len(out) == 23
    assert 6 not in {r["hour_utc"] for r in out}


def test_fetch_hourly_mrms_tries_primary_first_then_fallback():
    # Primary returns None, fallback returns some data
    primary_resp = _make_response({"hourly": {"time": [], "precipitation": []}})

    fallback_data = {"data": [{"precip_in": 0.05 if h == 10 else 0.0} for h in range(24)]}
    fallback_resp = _make_response(fallback_data)

    call_log = []
    def side(url, *a, **kw):
        call_log.append(url)
        if "open-meteo" in url:
            return primary_resp
        return fallback_resp

    with patch("backtest.observations.requests.get", side_effect=side):
        out = fetch_hourly_mrms(STATION, "2026-11-01")

    # Open-Meteo called first; IEM called as fallback
    assert any("open-meteo" in u for u in call_log)
    assert any("iemre/hourly" in u for u in call_log)
    # IEM fallback returned data for hour 10
    assert out is not None
    hours = [r["hour_utc"] for r in out]
    assert 10 in hours

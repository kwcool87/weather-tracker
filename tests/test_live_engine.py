"""Unit tests for engine/live_engine.py — no network required."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from engine import live_engine


def _fake_model(model_id: str, start_utc: datetime, n_hours: int = 48, temp_bias: float = 0.0,
                precip_at: dict[int, float] | None = None, code: int = 1) -> dict:
    precip_at = precip_at or {}
    times, t2m, dp, rh, app, pr, wc, cc, pmsl, ws, wd, wg = ([] for _ in range(12))
    for i in range(n_hours):
        t = start_utc + timedelta(hours=i)
        times.append(t.strftime("%Y-%m-%dT%H:00"))
        t2m.append(40.0 + temp_bias + i * 0.1)
        dp.append(30.0 + temp_bias)
        rh.append(70.0)
        app.append(38.0 + temp_bias)
        pr.append(precip_at.get(i, 0.0))
        wc.append(code)
        cc.append(50)
        pmsl.append(1013.0)
        ws.append(10.0)
        wd.append(180.0)
        wg.append(15.0)
    return {
        "model": model_id,
        "hourly": {
            "time": times, "temperature_2m": t2m, "dew_point_2m": dp,
            "relative_humidity_2m": rh, "apparent_temperature": app,
            "precipitation": pr, "weather_code": wc, "cloud_cover": cc,
            "pressure_msl": pmsl, "wind_speed_10m": ws,
            "wind_direction_10m": wd, "wind_gusts_10m": wg,
        },
        "hourly_units": {},
    }


def test_blend_hourly_equal_weight_mean():
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    m1 = _fake_model("ecmwf_ifs025", start, temp_bias=0.0)   # starts 40°F
    m2 = _fake_model("gfs_seamless",  start, temp_bias=4.0)  # starts 44°F
    m3 = _fake_model("icon_seamless", start, temp_bias=-2.0) # starts 38°F
    hourly, prov = live_engine.blend_hourly([m1, m2, m3])
    assert hourly, "no hours blended"
    # Equal-weight: (40 + 44 + 38) / 3 = 40.67
    assert hourly[0]["temperature_2m"] == pytest.approx(40.67, abs=0.01)
    assert hourly[0]["model_count"] == 3
    assert prov["models_returned"] == ["ecmwf_ifs025", "gfs_seamless", "icon_seamless"]


def test_blend_pop_is_fraction_of_models_with_precip():
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    m1 = _fake_model("ecmwf", start, precip_at={0: 0.05, 1: 0.0})  # hour 0 wet
    m2 = _fake_model("gfs",   start, precip_at={0: 0.02, 1: 0.03}) # both wet
    m3 = _fake_model("icon",  start, precip_at={0: 0.0,  1: 0.0})  # both dry
    m4 = _fake_model("gem",   start, precip_at={0: 0.1,  1: 0.0})  # hour 0 wet
    hourly, _ = live_engine.blend_hourly([m1, m2, m3, m4])
    # Hour 0: 3 of 4 wet → 75%
    assert hourly[0]["precipitation_probability"] == 75
    # Hour 1: 1 of 4 wet → 25%
    assert hourly[1]["precipitation_probability"] == 25


def test_blend_precip_mean():
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    m1 = _fake_model("ecmwf", start, precip_at={0: 0.1})
    m2 = _fake_model("gfs",   start, precip_at={0: 0.3})
    hourly, _ = live_engine.blend_hourly([m1, m2])
    assert hourly[0]["precipitation"] == pytest.approx(0.2, abs=0.001)


def test_blend_weather_code_mode_breaks_tie_by_severity():
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    # two models with thunder (95), two with clear (0) → tied, severity picks 95
    m1 = _fake_model("a", start, code=95)
    m2 = _fake_model("b", start, code=95)
    m3 = _fake_model("c", start, code=0)
    m4 = _fake_model("d", start, code=0)
    hourly, _ = live_engine.blend_hourly([m1, m2, m3, m4])
    assert hourly[0]["weather_code"] == 95


def test_blend_rejects_past_hours():
    # Model data that starts 2 hours in the past must be dropped
    past = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    m = _fake_model("ecmwf", past, n_hours=24)
    hourly, _ = live_engine.blend_hourly([m])
    assert hourly, "all hours dropped — should have kept future portion"
    first_t = datetime.fromisoformat(hourly[0]["time"].replace("Z", "+00:00"))
    assert first_t >= datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def test_derive_daily_min_max_from_hourly():
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    # synthesize a 72-hour hourly with varying temps
    hourly = []
    for i in range(72):
        t = start + timedelta(hours=i)
        # saw-tooth: 20 → 60 → 20
        temp = 20 + abs((i % 24) - 12) * (40/12)  # roughly 20 at midnight, 60 at noon UTC
        hourly.append({
            "time": t.strftime("%Y-%m-%dT%H:00Z"),
            "temperature_2m": temp,
            "precipitation": 0.05 if i % 10 == 0 else 0.0,
            "precipitation_probability": 50 if i % 10 == 0 else 10,
            "weather_code": 1,
        })
    daily = live_engine.derive_daily(hourly)
    assert len(daily) >= 1
    assert all(d["temperature_max_f"] is not None for d in daily)
    assert all(d["temperature_max_f"] >= d["temperature_min_f"] for d in daily)
    # precip sum nonzero
    assert sum(d["precipitation_sum_in"] for d in daily) > 0


def test_payload_requires_at_least_one_model(monkeypatch):
    monkeypatch.setattr(live_engine, "fetch_raw_model", lambda m: None)
    with pytest.raises(RuntimeError, match="No raw numerical models"):
        live_engine.build_live_engine_payload()


def test_payload_is_serializable(monkeypatch):
    start = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    monkeypatch.setattr(live_engine, "fetch_raw_model",
                         lambda m: _fake_model(m, start, n_hours=240))
    monkeypatch.setattr(live_engine, "fetch_observed_current", lambda: None)
    monkeypatch.setattr(live_engine, "load_recent_prospective_records",
                         lambda hours_back=12, station="FTCY": [])
    payload = live_engine.build_live_engine_payload()
    # Must round-trip through JSON
    s = json.dumps(payload, default=str)
    rt = json.loads(s)
    assert rt["algorithm_version"] == "live_engine_v1"
    assert len(rt["hourly"]) <= 240
    assert len(rt["daily"]) <= 10
    assert rt["provenance"]["hourly_blend"]["models_returned"]


def test_operating_windows_from_records_keeps_latest_per_horizon():
    now = datetime.now(timezone.utc)
    recs = [
        {"variant_id": "op_window_hrrr_cal", "horizon_name": "op_window_1h",
         "probability_dry": 0.5, "probability_wet": 0.5,
         "issuance_utc": (now - timedelta(hours=6)).isoformat(),
         "valid_period_hours": 1.0, "station_id": "FTCY",
         "valid_start_utc": now.isoformat(), "valid_end_utc": (now + timedelta(hours=1)).isoformat(),
         "algorithm_version": "op_win_hrrr_cal_v1"},
        {"variant_id": "op_window_hrrr_cal", "horizon_name": "op_window_1h",
         "probability_dry": 0.9, "probability_wet": 0.1,
         "issuance_utc": (now - timedelta(hours=1)).isoformat(),
         "valid_period_hours": 1.0, "station_id": "FTCY",
         "valid_start_utc": now.isoformat(), "valid_end_utc": (now + timedelta(hours=1)).isoformat(),
         "algorithm_version": "op_win_hrrr_cal_v1"},
    ]
    out = live_engine.operating_windows_from_records(recs)
    assert len(out) == 1
    assert out[0]["probability_dry"] == 0.9  # latest


def test_exceedance_prefers_full_over_degraded():
    now = datetime.now(timezone.utc)
    recs = [
        {"variant_id": "integrated_engine_v1_degraded_noens",
         "issuance_utc": now.isoformat(),
         "prob_ge_0.10in": 0.3, "prob_ge_0.25in": 0.1,
         "valid_start_utc": now.isoformat(), "valid_end_utc": (now + timedelta(hours=24)).isoformat()},
        {"variant_id": "integrated_engine_v1_full",
         "issuance_utc": (now - timedelta(hours=1)).isoformat(),
         "prob_ge_0.10in": 0.8, "prob_ge_0.25in": 0.5,
         "valid_start_utc": now.isoformat(), "valid_end_utc": (now + timedelta(hours=24)).isoformat()},
    ]
    out = live_engine.exceedance_24h_from_records(recs)
    assert out is not None
    assert out["variant"] == "integrated_engine_v1_full"
    assert out["probabilities"][0.10] == 0.8

"""Tests for engine.rolling_opwindows — true rolling op-window generator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine.rolling_opwindows import generate_rolling_opwindows, METHODOLOGY_VERSION, EPISTEMIC_FLOOR

UTC = timezone.utc
NOW = datetime(2026, 12, 26, 15, 0, tzinfo=UTC)
# Hourly series must start at the hour containing NOW (window_start = NOW)
HOURLY_START = NOW.replace(minute=0, second=0, microsecond=0)


def _make_hourly(start: datetime, n: int, pops: list[int] | int = 0, precip: float = 0.0):
    """Build an hourly series starting at `start`, N rows, each with
    given POP (int %) and precipitation. pops can be list of per-hour values."""
    if isinstance(pops, int):
        pops = [pops] * n
    return [
        {
            "time": (start + timedelta(hours=i)).isoformat(),
            "precipitation": precip,
            "precipitation_probability": pops[i],
            "temperature_2m": 50.0, "weather_code": 1,
        }
        for i in range(n)
    ]


def test_all_dry_hours_give_floored_dry_probability():
    """v2 epistemic floor: deterministic model agreement is NOT 100%
    certainty. Raw 1.0 must clamp to 1 - EPISTEMIC_FLOOR."""
    hourly = _make_hourly(HOURLY_START, 24, pops=0, precip=0)
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=NOW)
    assert len(out) == 6  # horizons 1/2/4/6/8/12
    for row in out:
        assert row["probability_dry"] == pytest.approx(1.0 - EPISTEMIC_FLOOR, abs=1e-6)
        assert row["probability_wet"] == pytest.approx(EPISTEMIC_FLOOR, abs=1e-6)
        assert "epistemic_floor" in row["components_used"]
        assert row["methodology_version"] == METHODOLOGY_VERSION


def test_all_wet_hours_give_floored_wet_probability():
    """Same floor on the other tail: raw 0.0 clamps to EPISTEMIC_FLOOR."""
    hourly = _make_hourly(HOURLY_START, 24, pops=100, precip=0.1)
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=NOW)
    for row in out:
        assert row["probability_dry"] == pytest.approx(EPISTEMIC_FLOOR, abs=1e-6)
        assert row["probability_wet"] == pytest.approx(1.0 - EPISTEMIC_FLOOR, abs=1e-6)
        assert "epistemic_floor" in row["components_used"]


def test_horizons_start_at_now_and_cover_stated_duration():
    """Windows must START as close as possible to NOW and extend exactly N hours.
    Previously this started at next-top-of-hour; v2 fixes the labels."""
    hourly = _make_hourly(HOURLY_START, 24, pops=10)
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=NOW)
    for row in out:
        start = datetime.fromisoformat(row["valid_start_utc"])
        end   = datetime.fromisoformat(row["valid_end_utc"])
        horizon = int(row["horizon"].replace("op_window_", "").replace("h", ""))
        # Start within 60s of NOW (we normalize to seconds, not minutes)
        assert abs((start - NOW).total_seconds()) < 60, \
            f"{row['horizon']}: window must start ~now, got {start} vs now={NOW}"
        assert (end - start) == timedelta(hours=horizon)


def test_window_start_handles_fractional_first_hour():
    """A window starting at :37 past NOW's hour should weight the first
    hourly cell by 23/60 and the last by 37/60."""
    now_mid = NOW.replace(minute=37, second=0)
    hourly = _make_hourly(HOURLY_START, 24, pops=50)   # 50% every hour
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=now_mid)
    one = next(r for r in out if r["horizon"] == "op_window_1h")
    # p_dry = (1 - 0.5 * 23/60) * (1 - 0.5 * 37/60) = (1 - 0.1917) * (1 - 0.3083)
    #       = 0.8083 * 0.6917 = 0.559
    assert 0.55 < one["probability_dry"] < 0.57, f"expected ~0.56, got {one['probability_dry']}"


def test_insufficient_coverage_returns_null_probability_not_fake():
    """Only 2 hours of hourly data available; the 4h window reaches into
    missing cells and must return null, not invent."""
    hourly = _make_hourly(HOURLY_START, 2, pops=20)
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=NOW)
    # 1h and 2h have coverage; longer horizons don't.
    short = [r for r in out if r["horizon"] in ("op_window_1h", "op_window_2h")]
    long_horizons = [r for r in out if r["horizon"] not in ("op_window_1h", "op_window_2h")]
    for r in short:
        assert r["probability_dry"] is not None
    for r in long_horizons:
        assert r["probability_dry"] is None
        assert "insufficient" in r["notes"]


def test_rid_wet_obs_reduces_short_horizon_dry_probability():
    """Observation-conditioned: if RID reports rain, next-1h dry prob
    must be significantly reduced from the model-blend baseline."""
    hourly = _make_hourly(HOURLY_START, 24, pops=20)
    obs = {"is_currently_wet": True, "precip_last_hour_in": 0.05, "station": "RID"}
    out_dry  = generate_rolling_opwindows(hourly, observation={"is_currently_wet": False}, now_utc=NOW)
    out_wet  = generate_rolling_opwindows(hourly, observation=obs, now_utc=NOW)
    # For 1-h horizon, wet conditioning must cut p_dry
    one_dry = next(r for r in out_dry if r["horizon"] == "op_window_1h")
    one_wet = next(r for r in out_wet if r["horizon"] == "op_window_1h")
    assert one_wet["probability_dry"] < one_dry["probability_dry"]
    assert "rid_obs_wet" in one_wet["components_used"]
    # And 12-h horizon should NOT be affected (distance-decaying)
    twelve_dry = next(r for r in out_dry if r["horizon"] == "op_window_12h")
    twelve_wet = next(r for r in out_wet if r["horizon"] == "op_window_12h")
    assert twelve_dry["probability_dry"] == twelve_wet["probability_dry"]


def test_no_hard_cap_applied():
    """Replace the old 20% hard cap. A rainy-nearby observation
    reduces dry probability proportionally, not to a fixed value."""
    # Scenario 1: model says 0% rain next hour, RID reporting rain
    hourly_dry_models = _make_hourly(HOURLY_START, 24, pops=0)
    obs = {"is_currently_wet": True, "precip_last_hour_in": 0.01, "station": "RID"}
    out = generate_rolling_opwindows(hourly_dry_models, observation=obs, now_utc=NOW)
    one = next(r for r in out if r["horizon"] == "op_window_1h")
    # Base was 1.0, multiplier is 0.45 -> 0.45
    assert one["probability_dry"] == pytest.approx(0.45, abs=0.01)

    # Scenario 2: model says 50% any-hour rain, RID reporting rain
    hourly_half = _make_hourly(HOURLY_START, 24, pops=50)
    out2 = generate_rolling_opwindows(hourly_half, observation=obs, now_utc=NOW)
    one2 = next(r for r in out2 if r["horizon"] == "op_window_1h")
    # Base was 0.5, multiplier 0.45 -> 0.225
    assert one2["probability_dry"] == pytest.approx(0.225, abs=0.01)
    # Explicitly check we did NOT bottom out at the old 0.20 cap
    assert one2["probability_dry"] != 0.20
    # Nor at the new EPISTEMIC_FLOOR (0.225 > floor so no clamp)
    assert "epistemic_floor" not in one2["components_used"]


def test_mrms_nowcast_outweighs_rid_station_obs():
    """A FTCY-location nowcast showing wet is stronger evidence than
    a RID station obs because RID is 15 mi away and may not reflect
    FTCY conditions."""
    hourly = _make_hourly(HOURLY_START, 24, pops=10)
    obs = {"is_currently_wet": False, "precip_last_hour_in": 0.0, "station": "RID"}
    nowcast_wet = {"status": "ok", "hourly_pop": {"1": 0.8, "2": 0.6}}
    out = generate_rolling_opwindows(hourly, observation=obs, now_utc=NOW, nowcast=nowcast_wet)
    one = next(r for r in out if r["horizon"] == "op_window_1h")
    # Base (1-0.1)^1 = 0.9, nowcast multiplier 0.15 -> ~0.135
    assert one["probability_dry"] == pytest.approx(0.135, abs=0.02)
    assert "mrms_nowcast_wet" in one["components_used"]


def test_output_records_full_provenance():
    hourly = _make_hourly(HOURLY_START, 24, pops=10)
    out = generate_rolling_opwindows(hourly, observation=None, now_utc=NOW)
    required_keys = {"horizon", "window_hours", "probability_dry", "probability_wet",
                     "methodology_version", "components_used", "valid_start_utc",
                     "valid_end_utc", "issuance_utc", "source", "per_hour_pop"}
    for row in out:
        missing = required_keys - row.keys()
        assert not missing, f"{row['horizon']} missing provenance keys: {missing}"

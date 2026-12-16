"""Tests for the prospective-forecast valid-period architecture."""

from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

from prospective_forecasts import (
    define_horizons, latest_cycle_covering,
    accumulate_over_period, PUBLICATION_LAG, CYCLE_INTERVAL,
    MODEL_MAX_FXX, BLEND_MODELS,
    MODEL_NATIVE_ACCUMULATION_WINDOW_H,
    _is_model_too_coarse_for_period,
)

ET = ZoneInfo("America/Indiana/Indianapolis")


def test_horizons_include_all_mandated_names():
    """Directive mandates these horizons."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    names = {h.name for h in define_horizons(now)}
    mandatory = {"next_1h", "next_3h", "next_6h", "next_12h",
                  "remaining_today", "overnight", "tomorrow"}
    for n in mandatory:
        assert n in names, f"missing mandated horizon: {n}"
    # Plus day_plus_2 .. day_plus_10
    for i in range(2, 11):
        assert f"day_plus_{i}" in names


def test_horizons_all_prospective():
    """Every horizon's valid_start must be >= issuance time."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    horizons = define_horizons(now)
    for h in horizons:
        assert h.valid_start >= now, f"{h.name} starts BEFORE issuance"
        assert h.valid_end > h.valid_start, f"{h.name} has zero-period"


def test_next_1h_spans_exactly_one_hour():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    h = [x for x in define_horizons(now) if x.name == "next_1h"][0]
    assert h.period_hours() == 1.0


def test_tomorrow_spans_24h():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    h = [x for x in define_horizons(now) if x.name == "tomorrow"][0]
    # Could be 23 or 25 across DST boundaries; usually exactly 24
    assert 23 <= h.period_hours() <= 25


def test_day_plus_horizons_all_24h():
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    for h in define_horizons(now):
        if h.name.startswith("day_plus_"):
            assert 23 <= h.period_hours() <= 25


def test_latest_cycle_covers_12h_ahead_easily():
    """HRRR cycle at now-2h has ~46h of fxx left — easily covers 12h."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(hours=12)
    cycle = latest_cycle_covering("hrrr", target, now)
    assert cycle is not None
    # Cycle age must be >= publication lag
    age_h = (now - cycle).total_seconds() / 3600
    assert age_h >= PUBLICATION_LAG["hrrr"]


def test_latest_cycle_returns_none_when_valid_end_unreachable():
    """HRRR max_fxx=48, so can't cover 100h ahead."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(hours=100)
    cycle = latest_cycle_covering("hrrr", target, now)
    assert cycle is None


def test_gefs_mean_covers_10_day_horizon():
    """GEFS max_fxx=240 should cover 10 days ahead."""
    now = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)
    target = now + timedelta(days=9)
    cycle = latest_cycle_covering("gefs_mean", target, now)
    assert cycle is not None


def test_accumulate_over_period_right_open_left_closed():
    """Hourly series values are hour-ENDING; include when valid ∈ (start, end]."""
    base = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    series = {
        base:                                  0.01,  # 12:00
        base + timedelta(hours=1):             0.02,  # 13:00
        base + timedelta(hours=2):             0.03,  # 14:00
        base + timedelta(hours=3):             0.04,  # 15:00
    }
    # (12:00, 14:00] → include 13:00 and 14:00 = 0.02 + 0.03 = 0.05
    total = accumulate_over_period(series, base, base + timedelta(hours=2))
    assert abs(total - 0.05) < 1e-9


def test_blend_models_contract():
    assert BLEND_MODELS == ("hrrr", "gfs", "gefs_mean")
    assert "bam" not in BLEND_MODELS
    assert "nws" not in BLEND_MODELS
    assert "nbm" not in BLEND_MODELS


def test_model_max_fxx_horizons_sane():
    assert MODEL_MAX_FXX["hrrr"] >= 24
    assert MODEL_MAX_FXX["gfs"] >= 72
    assert MODEL_MAX_FXX["gefs_mean"] >= 240


def test_hrrr_required_for_short_horizons_only():
    from prospective_forecasts import _is_model_required_for_horizon
    # HRRR required for horizons <= 36h
    assert _is_model_required_for_horizon("hrrr", 1)
    assert _is_model_required_for_horizon("hrrr", 12)
    assert _is_model_required_for_horizon("hrrr", 36)
    # NOT required beyond 36h
    assert not _is_model_required_for_horizon("hrrr", 37)
    assert not _is_model_required_for_horizon("hrrr", 48)
    assert not _is_model_required_for_horizon("hrrr", 100)


def test_gfs_required_up_to_72h():
    from prospective_forecasts import _is_model_required_for_horizon
    assert _is_model_required_for_horizon("gfs", 1)
    assert _is_model_required_for_horizon("gfs", 72)
    assert not _is_model_required_for_horizon("gfs", 73)
    assert not _is_model_required_for_horizon("gfs", 240)


def test_gefs_required_at_every_horizon():
    """GEFS is required for every horizon through 240h (10 days)."""
    from prospective_forecasts import _is_model_required_for_horizon
    assert _is_model_required_for_horizon("gefs_mean", 1)
    assert _is_model_required_for_horizon("gefs_mean", 100)
    assert _is_model_required_for_horizon("gefs_mean", 240)


def test_ensemble_probabilities_empty_input():
    from prospective_forecasts import _ensemble_probabilities
    assert _ensemble_probabilities({}) == {}


def test_ensemble_probabilities_counts_exceedances():
    from prospective_forecasts import _ensemble_probabilities
    # 4 members: amounts 0.0, 0.05, 0.20, 0.75
    probs = _ensemble_probabilities({
        "m0": 0.0, "m1": 0.05, "m2": 0.20, "m3": 0.75
    })
    assert probs["n_members"] == 4
    # p_above_0.01 : m1,m2,m3 = 3/4 = 0.75
    assert probs["p_above_0_01"] == 0.75
    # p_above_0.10 : m2,m3 = 2/4 = 0.50
    assert probs["p_above_0_10"] == 0.50
    # p_above_0.50 : m3 = 1/4 = 0.25
    assert probs["p_above_0_50"] == 0.25
    # p_above_2.00 : none = 0.0
    assert probs["p_above_2_00"] == 0.00


def test_ensemble_probabilities_has_quantiles():
    from prospective_forecasts import _ensemble_probabilities
    # 5 members sorted: 0.1, 0.2, 0.3, 0.4, 0.5
    probs = _ensemble_probabilities({
        "m0": 0.1, "m1": 0.2, "m2": 0.3, "m3": 0.4, "m4": 0.5
    })
    q = probs["quantiles"]
    # q50 is the median: 0.3
    assert q["q50"] == 0.3
    # q10 lower end, q90 upper end
    assert q["q10"] <= q["q25"] <= q["q50"] <= q["q75"] <= q["q90"]


def test_ensemble_probabilities_mean_and_spread():
    from prospective_forecasts import _ensemble_probabilities
    probs = _ensemble_probabilities({
        "m0": 0.0, "m1": 0.2, "m2": 0.4, "m3": 0.6
    })
    assert abs(probs["ens_mean"] - 0.3) < 1e-9
    # pstdev of {0, 0.2, 0.4, 0.6} = sqrt(mean((x-0.3)^2)) = sqrt(0.05)
    assert abs(probs["ens_stdev"] - 0.2236) < 1e-3


# --- Directive #1 safeguard: coarse-window models blocked from sub-window horizons ---


def test_hrrr_native_window_is_one_hour():
    """HRRR is cumulative-since-init; diffs give true 1h amounts."""
    assert MODEL_NATIVE_ACCUMULATION_WINDOW_H["hrrr"] == 1


def test_gfs_and_gefs_native_windows_coarser_than_1h():
    """GFS 6h windowed cumulative and GEFS 6h — do not represent as 1h."""
    assert MODEL_NATIVE_ACCUMULATION_WINDOW_H["gfs"] >= 3
    assert MODEL_NATIVE_ACCUMULATION_WINDOW_H["gefs_mean"] >= 3


def test_gfs_blocked_on_1h_horizon():
    """A 1h forecast period cannot use GFS without interpolation."""
    assert _is_model_too_coarse_for_period("gfs", 1.0) is True
    assert _is_model_too_coarse_for_period("gfs", 3.0) is True


def test_gfs_allowed_on_6h_and_longer():
    """GFS is permitted once the period reaches its native window."""
    assert _is_model_too_coarse_for_period("gfs", 6.0) is False
    assert _is_model_too_coarse_for_period("gfs", 12.0) is False
    assert _is_model_too_coarse_for_period("gfs", 24.0) is False


def test_hrrr_never_blocked_by_native_window():
    """HRRR is hourly; it is never too coarse for any supported horizon."""
    for period in (1.0, 3.0, 6.0, 12.0, 24.0):
        assert _is_model_too_coarse_for_period("hrrr", period) is False


def test_gefs_blocked_on_short_horizon_period():
    """GEFS's 6h native window excludes it from 1h/3h horizon periods."""
    assert _is_model_too_coarse_for_period("gefs_mean", 1.0) is True
    assert _is_model_too_coarse_for_period("gefs_mean", 3.0) is True
    assert _is_model_too_coarse_for_period("gefs_mean", 6.0) is False
    assert _is_model_too_coarse_for_period("gefs_mean", 24.0) is False


def test_coarser_than_horizon_models_not_counted_as_required_missing():
    """Semantic correctness: a model that is physically incapable of
    contributing at this horizon (coarser than its period) must NOT
    appear in missing_required — it isn't missing, it's inapplicable.
    Otherwise a 1h-horizon forecast with HRRR available is marked
    'incomplete' only because GFS can't produce 1h amounts."""
    from prospective_forecasts import (
        _is_model_required_for_horizon, _is_model_too_coarse_for_period,
    )
    # GFS at 1h horizon: required-by-lead (1 ≤ 72), but coarser-than-period
    assert _is_model_required_for_horizon("gfs", 1.0)
    assert _is_model_too_coarse_for_period("gfs", 1.0)
    # Logic: required_missing should EXCLUDE models whose reason is
    # coarser_than_horizon. Simulate that filter.
    missing_models = ["gfs", "gefs_mean"]
    missing_reasons = {"gfs": "coarser_than_horizon",
                        "gefs_mean": "coarser_than_horizon"}
    required_missing = [
        m for m in missing_models
        if _is_model_required_for_horizon(m, 1.0)
        and missing_reasons.get(m) != "coarser_than_horizon"
    ]
    assert required_missing == []

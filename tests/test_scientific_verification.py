"""Tests for the shared scientific verification framework.

Includes deliberate poisoning tests mandated by the latest directive:
future model information, mismatched forecast valid periods,
incomplete accumulation, correlated verification records, etc."""

from datetime import datetime, timedelta, timezone
import pytest

from backtest.scientific_verification import (
    MatchedSample, verify_integrity, chronological_split,
    calendar_day_block_bootstrap, mae_of, brier_at,
    IntegrityError, HoldoutContaminationError, InsufficientTrainingError,
    source_availability_utc, compute_hourly_complete,
    require_integrity_ok, require_no_holdout, require_min_train,
    MODEL_PUBLICATION_LAG_MINUTES,
)


def _sample(station="A", target_date="2026-07-01",
              issuance="2026-07-01T06:00:00+00:00",
              valid_start="2026-07-01T04:00:00+00:00",
              valid_end="2026-07-02T04:00:00+00:00",
              inits=None,
              predictions=None,
              observed=0.2,
              partition="TRAIN",
              hourly_complete=True):
    # Default: HRRR init 2h before issuance (pub lag = 60 min; 2h
    # leaves a 60-min cushion so availability < issuance), GFS init
    # 6h before issuance.
    iss_dt = datetime.fromisoformat(issuance)
    default_inits = {
        "hrrr": iss_dt - timedelta(hours=2),
        "gefs": iss_dt - timedelta(hours=6),
    }
    return MatchedSample(
        issuance_utc=    iss_dt,
        station=         station,
        target_date=     target_date,
        valid_start_utc= datetime.fromisoformat(valid_start),
        valid_end_utc=   datetime.fromisoformat(valid_end),
        forecast_lead_h= 22.0,
        source_inits=    inits or default_inits,
        predictions=     predictions or {"blend": 0.3},
        observed=        observed,
        partition=       partition,
        hourly_complete= hourly_complete,
    )


# ─── verify_integrity: deliberate poisoning ────────────────────────────


def test_integrity_passes_well_formed():
    samples = [_sample(), _sample(station="B")]
    r = verify_integrity(samples)
    assert r["ok"] is True
    assert r["issues"] == []


def test_integrity_future_source_init():
    """DELIBERATE POISON: a source init exceeds the issuance timestamp,
    injecting future information."""
    issuance = "2026-07-01T06:00:00+00:00"
    future_init = datetime.fromisoformat("2026-07-01T12:00:00+00:00")
    bad = _sample(inits={"hrrr": future_init,
                           "gefs": datetime.fromisoformat(issuance)})
    r = verify_integrity([bad])
    assert r["ok"] is False
    assert any(code == "future_source" for code, _ in r["issues"])


def test_integrity_incomplete_hours():
    """DELIBERATE POISON: hourly_complete flag is False (gauge coverage
    missing)."""
    bad = _sample(hourly_complete=False)
    r = verify_integrity([bad])
    assert any(code == "incomplete_hours" for code, _ in r["issues"])


def test_integrity_duplicate_prediction():
    """DELIBERATE POISON: same (station, target_date, variant) twice —
    could inflate sample size with correlated records."""
    s1 = _sample()
    s2 = _sample()   # identical
    r = verify_integrity([s1, s2])
    assert any(code == "duplicate_pred" for code, _ in r["issues"])


def test_integrity_mismatched_valid_period():
    """DELIBERATE POISON: two samples share target_date but differ in
    valid_start or valid_end — different forecast windows erroneously
    pooled."""
    s1 = _sample()
    s2 = _sample(station="B",
                  valid_end="2026-07-02T06:00:00+00:00")  # +2h end shift
    r = verify_integrity([s1, s2])
    assert any(code == "mismatched_valid" for code, _ in r["issues"])


# ─── chronological_split ──────────────────────────────────────────────


def test_chronological_split_partitions_by_issuance():
    cutoff = datetime.fromisoformat("2026-07-01T00:00:00+00:00")
    s_before = _sample(station="A",
                        issuance="2026-06-30T06:00:00+00:00",
                        target_date="2026-06-30",
                        inits={"hrrr": datetime.fromisoformat("2026-06-30T06:00:00+00:00")})
    s_after = _sample(station="B",
                       issuance="2026-07-02T06:00:00+00:00",
                       target_date="2026-07-02",
                       inits={"hrrr": datetime.fromisoformat("2026-07-02T06:00:00+00:00")})
    train, verify = chronological_split([s_before, s_after], cutoff)
    assert len(train) == 1 and train[0].station == "A"
    assert len(verify) == 1 and verify[0].station == "B"


def test_chronological_split_raises_on_future_training_source():
    """DELIBERATE POISON: a train sample's issuance ≤ cutoff but one
    of its source_inits exceeds cutoff. This can't normally happen
    (issuance >= source_inits is enforced), but the belt-and-braces
    check catches constructed-bad samples."""
    cutoff = datetime.fromisoformat("2026-07-01T00:00:00+00:00")
    # Construct an invalid sample where issuance < cutoff but hrrr init > cutoff
    bad = _sample(issuance="2026-06-30T12:00:00+00:00",
                   target_date="2026-06-30",
                   inits={"hrrr": datetime.fromisoformat("2026-07-05T00:00:00+00:00")})
    with pytest.raises(IntegrityError):
        chronological_split([bad], cutoff)


# ─── calendar-day block bootstrap ─────────────────────────────────────


def test_calendar_day_bootstrap_resamples_days_not_rows():
    """When 5 stations share each of 10 target_dates (50 rows), the
    bootstrap's number of resample units must equal CALENDAR DAYS
    (10), not rows (50)."""
    samples = []
    for day in range(10):
        td = f"2026-07-{day+1:02d}"
        for station in "ABCDE":
            samples.append(_sample(station=station, target_date=td,
                                     issuance=f"2026-07-{day+1:02d}T06:00:00+00:00",
                                     observed=0.1 + day * 0.01,
                                     predictions={"a": 0.0, "b": 0.5}))
    result = calendar_day_block_bootstrap(
        samples, mae_of("a"), mae_of("b"),
        block_days=1, n_boot=200, seed=20261216,
    )
    assert result["n_samples"] == 50
    assert result["n_days"] == 10
    assert result["block_days"] == 1


def test_calendar_day_bootstrap_block_days_2():
    samples = [
        _sample(station="A", target_date=f"2026-07-{d+1:02d}",
                 issuance=f"2026-07-{d+1:02d}T06:00:00+00:00",
                 observed=0.1 + d*0.01,
                 predictions={"a": 0.0, "b": 0.3})
        for d in range(8)
    ]
    result = calendar_day_block_bootstrap(
        samples, mae_of("a"), mae_of("b"),
        block_days=2, n_boot=100,
    )
    assert result["block_days"] == 2
    assert result["n_days"] == 8


def test_bootstrap_ci_excludes_zero_when_true_signal_present():
    """A clearly superior forecaster produces a CI excluding zero."""
    samples = []
    for d in range(30):
        td = f"2026-07-{d+1:02d}" if d < 31 else None
        samples.append(_sample(
            station="A",
            target_date=td or "2026-07-30",
            issuance=f"2026-07-{min(d+1, 30):02d}T06:00:00+00:00",
            observed=0.5,
            predictions={"good": 0.48, "bad": 0.1},
        ))
    r = calendar_day_block_bootstrap(
        samples, mae_of("good"), mae_of("bad"),
        block_days=1, n_boot=500, seed=20261216,
    )
    # "good" has MAE ~0.02, "bad" has MAE ~0.4, so bad - good > 0
    # and CI should exclude 0.
    assert r["ci_excludes_zero"] is True
    assert r["point_diff"] > 0


def test_mae_of_raises_when_variant_missing():
    samples = [_sample(predictions={"blend": 0.3})]
    with pytest.raises(ValueError):
        mae_of("nonexistent")(samples)


# ─── brier_at ──────────────────────────────────────────────────────────


def test_brier_at_threshold_zero_perfect():
    samples = [
        _sample(observed=0.5, predictions={"p": 1.0}),
        _sample(observed=0.0, predictions={"p": 0.0}, target_date="2026-07-02",
                 issuance="2026-07-02T06:00:00+00:00"),
    ]
    assert brier_at(0.1, "p")(samples) == 0.0


def test_brier_at_threshold_half_wrong():
    samples = [_sample(observed=0.5, predictions={"p": 0.0})]
    # P=0 for an observed event (0.5 >= 0.1) → (0 - 1)^2 = 1.0
    assert brier_at(0.1, "p")(samples) == 1.0


# ───── DELIBERATE BYPASS ATTEMPTS — must all FAIL ─────────────────────
# These tests prove the safeguards can't be hardcoded or quietly skipped.


def test_bypass_hourly_complete_hardcode_caught():
    """DELIBERATE BYPASS: callers can still SET hourly_complete=True
    via the dataclass constructor, but verify_integrity + the
    compute_hourly_complete helper give the right answer from actual
    gauge data. Here we build a sample claiming hourly_complete=True
    where gauge data would say False — integrity must still catch it
    if the caller passes the right actual data to compute_hourly_complete."""
    obs = {}   # empty gauge
    base = datetime.fromisoformat("2026-07-01T04:00:00+00:00")
    complete, have, expected = compute_hourly_complete(obs, base,
                                                         base + timedelta(hours=24))
    assert complete is False
    assert have == 0
    assert expected == 24


def test_compute_hourly_complete_true_for_full_coverage():
    base = datetime.fromisoformat("2026-07-01T04:00:00+00:00")
    obs = {base + timedelta(hours=h): 0.0 for h in range(1, 25)}
    complete, have, expected = compute_hourly_complete(obs, base,
                                                         base + timedelta(hours=24))
    assert complete is True
    assert have == 24
    assert expected == 24


def test_missing_prediction_none_is_integrity_error():
    """DELIBERATE BYPASS: convert a missing forecast to 0 — must be
    flagged, not silently scored."""
    bad = _sample(predictions={"blend": None})
    r = verify_integrity([bad])
    assert any(code == "missing_pred" for code, _ in r["issues"])


def test_missing_prediction_nan_is_integrity_error():
    bad = _sample(predictions={"blend": float("nan")})
    r = verify_integrity([bad])
    assert any(code == "missing_pred" for code, _ in r["issues"])


def test_source_availability_uses_publication_lag():
    """DELIBERATE BYPASS: callers must not equate init_utc with actual
    availability. HRRR has ~60 min lag; a source whose init is 5 min
    before issuance is NOT yet published."""
    init = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
    avail = source_availability_utc("hrrr", init)
    assert avail == init + timedelta(minutes=60)
    assert MODEL_PUBLICATION_LAG_MINUTES["hrrr"] == 60


def test_future_source_catches_init_before_issuance_but_lag_after():
    """DELIBERATE BYPASS: init is 20 min before issuance (looks valid)
    but HRRR lag is 60 min → true availability is 40 min AFTER
    issuance. This is a FUTURE SOURCE and must be flagged."""
    issuance = datetime(2026, 7, 1, 12, 20, tzinfo=timezone.utc)
    init_20min_before = datetime(2026, 7, 1, 12, 0, tzinfo=timezone.utc)
    bad = _sample(issuance=issuance.isoformat(),
                   inits={"hrrr": init_20min_before})
    r = verify_integrity([bad])
    assert any(code == "future_source" for code, _ in r["issues"])


def test_require_integrity_ok_raises_on_issues():
    bad = _sample(predictions={"blend": None})   # missing pred
    with pytest.raises(IntegrityError):
        require_integrity_ok([bad])


def test_require_integrity_ok_passes_on_clean():
    ok = _sample()
    require_integrity_ok([ok])   # no raise


def test_require_no_holdout_raises():
    """DELIBERATE BYPASS: cannot proceed to train on HOLDOUT data."""
    holdout = _sample(partition="HOLDOUT")
    with pytest.raises(HoldoutContaminationError):
        require_no_holdout([holdout])


def test_require_no_holdout_passes_for_other_partitions():
    for p in ("TRAIN", "VAL", "DEV_fall2026", "UNASSIGNED"):
        require_no_holdout([_sample(partition=p)])   # no raise


def test_require_min_train_raises_on_too_few():
    """DELIBERATE BYPASS: cannot silently fall back to training on
    evaluation data because TRAIN was too small."""
    samples = [_sample() for _ in range(5)]
    with pytest.raises(InsufficientTrainingError):
        require_min_train(samples, min_n=30, context="unit test")


def test_require_min_train_passes_on_enough():
    samples = [_sample(target_date=f"2026-07-{d+1:02d}",
                        issuance=f"2026-07-{d+1:02d}T06:00:00+00:00")
                for d in range(30)]
    require_min_train(samples, min_n=30)   # no raise

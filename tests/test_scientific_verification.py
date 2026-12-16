"""Tests for the shared scientific verification framework.

Includes deliberate poisoning tests mandated by the latest directive:
future model information, mismatched forecast valid periods,
incomplete accumulation, correlated verification records, etc."""

from datetime import datetime, timedelta, timezone
import pytest

from backtest.scientific_verification import (
    MatchedSample, verify_integrity, chronological_split,
    calendar_day_block_bootstrap, mae_of, brier_at,
    IntegrityError,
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
    return MatchedSample(
        issuance_utc=    datetime.fromisoformat(issuance),
        station=         station,
        target_date=     target_date,
        valid_start_utc= datetime.fromisoformat(valid_start),
        valid_end_utc=   datetime.fromisoformat(valid_end),
        forecast_lead_h= 22.0,
        source_inits=    inits or {"hrrr": datetime.fromisoformat(issuance),
                                     "gefs": datetime.fromisoformat(issuance)},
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

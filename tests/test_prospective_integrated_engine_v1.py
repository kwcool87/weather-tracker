"""Regression tests for prospective_integrated_engine_v1.py — including
deliberate-poisoning tests required by the PR #168 correction directive.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import prospective_integrated_engine_v1 as pie


# -----------------------------------------------------------------------------
# Common valid period
# -----------------------------------------------------------------------------

def test_choose_valid_period_strictly_future():
    now = datetime(2026, 12, 20, 10, tzinfo=timezone.utc)
    vs, ve = pie.choose_valid_period(now)
    assert vs > now
    assert ve == vs + timedelta(hours=24)
    # vs is a top-of-day boundary
    assert vs.hour == 0 and vs.minute == 0


def test_choose_valid_period_covers_tomorrow():
    """If now is 23:30, valid_period must start at the NEXT day's 00Z."""
    now = datetime(2026, 12, 20, 23, 30, tzinfo=timezone.utc)
    vs, _ = pie.choose_valid_period(now)
    assert vs == datetime(2026, 12, 21, 0, tzinfo=timezone.utc)


# -----------------------------------------------------------------------------
# HRRR / GEFS cycle selection
# -----------------------------------------------------------------------------

def test_hrrr_cycle_must_cover_valid_end():
    """The selected cycle must have max_fxx reaching valid_end."""
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    valid_start = datetime(2026, 12, 21, 0, tzinfo=timezone.utc)
    valid_end = valid_start + timedelta(hours=24)
    c = pie.hrrr_cycle_covering(valid_start, valid_end, now)
    assert c is not None
    max_fxx = 48 if c.hour in (0, 6, 12, 18) else 18
    assert c + timedelta(hours=max_fxx) >= valid_end


def test_hrrr_cycle_rejects_off_cycle_with_insufficient_fxx():
    """A non-canonical cycle (not 00/06/12/18Z) only has 18h fxx — must
    be rejected when the valid period lies beyond that."""
    # Make up a moment where the ONLY candidate cycle would be 03Z
    # (off-cycle, 18h only), and valid_end is 30h after it.
    now = datetime(2026, 12, 20, 4, tzinfo=timezone.utc)
    cycle_03z = datetime(2026, 12, 20, 3, tzinfo=timezone.utc)
    valid_start = cycle_03z + timedelta(hours=10)
    valid_end = cycle_03z + timedelta(hours=30)
    # Cycle 00Z (canonical, max_fxx=48) ends at 12-22 00Z > valid_end → OK
    # Cycle 03Z (off, max_fxx=18) ends at 12-20 21Z < valid_end → REJECT
    c = pie.hrrr_cycle_covering(valid_start, valid_end, now)
    assert c is not None
    # Must be a canonical cycle
    assert c.hour in (0, 6, 12, 18)


def test_gefs_cycle_only_canonical_hours():
    """GEFS picker returns 00/06/12/18Z only."""
    now = datetime(2026, 12, 20, 15, tzinfo=timezone.utc)
    valid_start = datetime(2026, 12, 21, 0, tzinfo=timezone.utc)
    valid_end = valid_start + timedelta(hours=24)
    c = pie.gefs_cycle_covering(valid_start, valid_end, now)
    if c is not None:
        assert c.hour in (0, 6, 12, 18)


# -----------------------------------------------------------------------------
# Accumulation via research function
# -----------------------------------------------------------------------------

def test_accumulate_apcp_sums_correct_window():
    """Cumulative APCP at fxx=1..5 → per-hour increments → sum over hours
    whose hour_end ∈ (valid_start, valid_end]."""
    init = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)
    cumulative = {1: 5.0, 2: 10.0, 3: 20.0, 4: 25.0, 5: 25.0}
    # valid period (01Z, 04Z] → hours 2, 3, 4 → increments 5, 10, 5 = 20 mm
    valid_start = init + timedelta(hours=1)
    valid_end = init + timedelta(hours=4)
    accum = pie.accumulate_apcp_over_period(cumulative, init,
                                              valid_start, valid_end)
    # 20 mm ≈ 0.7874 inches
    assert accum is not None
    assert abs(accum - 20 * 0.0393700787) < 1e-6


def test_accumulate_apcp_missing_fxx_returns_none():
    """If the fxx range doesn't cover the valid period, return None."""
    init = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)
    cumulative = {1: 5.0, 2: 10.0}  # only 2 fxx steps
    valid_start = init + timedelta(hours=1)
    valid_end = init + timedelta(hours=4)
    accum = pie.accumulate_apcp_over_period(cumulative, init,
                                              valid_start, valid_end)
    assert accum is None


# -----------------------------------------------------------------------------
# Feature extraction + availability flags
# -----------------------------------------------------------------------------

def test_compute_features_insufficient_ensemble_flagged():
    """Below MIN_ENSEMBLE_MEMBERS → ensemble_ok False."""
    features, flags = pie.compute_features(
        ens_totals_in=[0.0] * 10,  # only 10 members
        nearest_in=0.05,
        neighborhood_values_in=[0.0] * 20,
    )
    assert flags["ensemble_ok"] is False
    assert flags["spatial_ok"] is True
    # ensemble feature keys ABSENT
    assert "ens_mean" not in features
    # spatial feature keys PRESENT
    assert "nearest" in features
    assert "p_above_0_10" in features


def test_compute_features_full_availability():
    features, flags = pie.compute_features(
        ens_totals_in=[0.1] * 31,
        nearest_in=0.05,
        neighborhood_values_in=[0.1] * 25,
    )
    assert flags["ensemble_ok"] is True
    assert flags["spatial_ok"] is True
    for k in ("ens_mean", "log_ens_mean", "sqrt_ens_mean", "ens_spread",
                "sqrt_ens_spread", "nearest", "log_nearest",
                "p_above_0_10", "footprint_frac_0_10"):
        assert k in features


def test_compute_features_no_spatial_and_no_ensemble():
    features, flags = pie.compute_features(
        ens_totals_in=[],
        nearest_in=None,
        neighborhood_values_in=None,
    )
    assert flags["ensemble_ok"] is False
    assert flags["spatial_ok"] is False
    assert not features


# -----------------------------------------------------------------------------
# Issue-records guards (deliberate-poisoning)
# -----------------------------------------------------------------------------

def _make_frozen_min() -> dict:
    """Minimal frozen shape so code paths exercise."""
    return {
        "engine_version":     "ipe_v1",
        "component_versions": {"spatial": "x", "csg_emos": "x", "two_stage": "x"},
        "two_stage": {
            "stage1_w": [0.5, 0.0], "stage1_b": 0.0,
            "stage2_w": [0.5, 0.0], "stage2_b": -0.5, "stage2_res_std": 1.0,
            "feature_names": ["log_ens_mean", "sqrt_ens_spread"],
            "n_train": 100, "n_wet_train": 30,
        },
        "csg_emos_v2": {
            "a0": 0.0, "a1": 1.0, "b0": 0.1, "b1": 0.5, "delta": 0.5,
            "feature_names": ["sqrt_ens_mean", "ens_spread"],
        },
        "spatial_models": [],
    }


def test_issue_records_poisoning_issuance_after_valid_start():
    """Deliberate poison: issuance is AFTER valid_start → ValueError."""
    frozen = _make_frozen_min()
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu - timedelta(hours=1)  # valid_start is BEFORE issuance
    ve = vs + timedelta(hours=24)
    features = {
        "log_ens_mean": 0.0, "sqrt_ens_spread": 0.1,
        "sqrt_ens_mean": 0.3, "ens_spread": 0.05,
    }
    flags = {"ensemble_ok": True, "spatial_ok": False}
    with pytest.raises(ValueError, match="NOT strictly prospective"):
        pie.issue_records(
            station="CMH",
            issuance_utc=iu, valid_start=vs, valid_end=ve,
            source_inits={"hrrr": iu - timedelta(hours=2)},
            availabilities={"hrrr": iu - timedelta(hours=1)},
            acquisition_utc=iu,
            features=features, availability_flags=flags,
            frozen=frozen,
            missing_components=[], missing_reasons={},
        )


def test_issue_records_poisoning_no_components_available():
    """Deliberate poison: ensemble AND spatial both unavailable → ValueError."""
    frozen = _make_frozen_min()
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = vs + timedelta(hours=24)
    with pytest.raises(ValueError, match="No component"):
        pie.issue_records(
            station="CMH",
            issuance_utc=iu, valid_start=vs, valid_end=ve,
            source_inits={}, availabilities={},
            acquisition_utc=iu,
            features={}, availability_flags={"ensemble_ok": False,
                                                 "spatial_ok": False},
            frozen=frozen,
            missing_components=["csg_emos_v2", "two_stage", "spatial"],
            missing_reasons={"ensemble": "none", "spatial": "none"},
        )


def test_issue_records_degraded_variant_when_spatial_missing():
    """Ensemble present but spatial absent → degraded variant_id."""
    frozen = _make_frozen_min()
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = vs + timedelta(hours=24)
    features = {
        "log_ens_mean": 0.0, "sqrt_ens_spread": 0.1,
        "sqrt_ens_mean": 0.3, "ens_spread": 0.05,
    }
    records = pie.issue_records(
        station="CMH",
        issuance_utc=iu, valid_start=vs, valid_end=ve,
        source_inits={"gefs_ensemble": iu - timedelta(hours=4)},
        availabilities={"gefs_ensemble": iu - timedelta(hours=1)},
        acquisition_utc=iu,
        features=features,
        availability_flags={"ensemble_ok": True, "spatial_ok": False},
        frozen=frozen,
        missing_components=["spatial"],
        missing_reasons={"spatial": "neighborhood unavailable"},
    )
    assert records
    for r in records:
        assert r["variant_id"] == "integrated_engine_v1_degraded_nospatial"
        assert r["status"] == "degraded"
        assert "spatial" in r["missing_components"]


def test_issue_records_degraded_variant_when_ensemble_missing():
    frozen = _make_frozen_min()
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = vs + timedelta(hours=24)
    frozen["spatial_models"] = [
        {"group": "point_plus_footprint", "threshold": T,
         "feature_names": ["log_nearest"],
         "standardize_means": [0.0], "standardize_stds": [1.0],
         "weights": [1.0], "bias": 0.0}
        for T in pie.THRESHOLDS
    ]
    features = {"log_nearest": 0.0, "nearest": 0.05,
                 "footprint_frac_0_10": 0.1, "footprint_frac_0_50": 0.0,
                 "p_above_0_10": 0.1, "p_above_0_25": 0.0,
                 "p_above_0_50": 0.0, "p_above_1_00": 0.0}
    records = pie.issue_records(
        station="CMH",
        issuance_utc=iu, valid_start=vs, valid_end=ve,
        source_inits={"hrrr": iu - timedelta(hours=2)},
        availabilities={"hrrr": iu - timedelta(hours=1)},
        acquisition_utc=iu,
        features=features,
        availability_flags={"ensemble_ok": False, "spatial_ok": True},
        frozen=frozen,
        missing_components=["csg_emos_v2", "two_stage"],
        missing_reasons={"ensemble": "only 10/31 members"},
    )
    assert records
    for r in records:
        assert r["variant_id"] == "integrated_engine_v1_degraded_noens"
        assert r["status"] == "degraded"


def test_issue_records_full_variant_coherent_and_complete():
    frozen = _make_frozen_min()
    frozen["spatial_models"] = [
        {"group": "point_plus_footprint", "threshold": T,
         "feature_names": ["log_nearest"],
         "standardize_means": [0.0], "standardize_stds": [1.0],
         "weights": [-1.0 * (T * 10 + 1)], "bias": 0.0}
        for T in pie.THRESHOLDS
    ]
    iu = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    vs = iu + timedelta(hours=1)
    ve = vs + timedelta(hours=24)
    features = {
        "log_ens_mean": 0.0, "sqrt_ens_spread": 0.1,
        "sqrt_ens_mean": 0.3, "ens_spread": 0.05,
        "log_nearest": 0.0, "nearest": 0.05,
        "footprint_frac_0_10": 0.2, "footprint_frac_0_50": 0.1,
        "p_above_0_10": 0.2, "p_above_0_25": 0.15,
        "p_above_0_50": 0.1, "p_above_1_00": 0.02,
    }
    records = pie.issue_records(
        station="CMH",
        issuance_utc=iu, valid_start=vs, valid_end=ve,
        source_inits={"hrrr": iu - timedelta(hours=2),
                       "gefs_ensemble": iu - timedelta(hours=4)},
        availabilities={"hrrr": iu - timedelta(hours=1),
                          "gefs_ensemble": iu - timedelta(hours=1)},
        acquisition_utc=iu,
        features=features,
        availability_flags={"ensemble_ok": True, "spatial_ok": True},
        frozen=frozen,
        missing_components=[], missing_reasons={},
    )
    assert len(records) == len(pie.THRESHOLDS)
    for r in records:
        assert r["variant_id"] == "integrated_engine_v1_full"
        assert r["status"] == "complete"
        assert r["coherent_exceedance"] is True
    # Coherence: P(≥0.10) ≥ P(≥0.25) ≥ P(≥0.50) ≥ P(≥1.00)
    probs = [(r["exceedance_threshold_in"], r["probability"]) for r in records]
    probs.sort()
    for i in range(len(probs) - 1):
        assert probs[i][1] >= probs[i + 1][1] - 1e-9


# -----------------------------------------------------------------------------
# Immutable record identifier
# -----------------------------------------------------------------------------

def test_record_id_deterministic():
    kwargs = dict(
        variant_id="integrated_engine_v1_full",
        station="CMH",
        issuance_utc=datetime(2026, 12, 20, tzinfo=timezone.utc),
        valid_start=datetime(2026, 12, 21, tzinfo=timezone.utc),
        valid_end=datetime(2026, 12, 22, tzinfo=timezone.utc),
        threshold=0.10,
        source_inits={"hrrr": datetime(2026, 12, 20, tzinfo=timezone.utc)},
    )
    assert pie.record_id_for(**kwargs) == pie.record_id_for(**kwargs)


def test_record_id_differs_on_different_valid_period():
    base = dict(
        variant_id="integrated_engine_v1_full",
        station="CMH",
        issuance_utc=datetime(2026, 12, 20, tzinfo=timezone.utc),
        valid_start=datetime(2026, 12, 21, tzinfo=timezone.utc),
        valid_end=datetime(2026, 12, 22, tzinfo=timezone.utc),
        threshold=0.10,
        source_inits={"hrrr": datetime(2026, 12, 20, tzinfo=timezone.utc)},
    )
    changed = dict(base)
    changed["valid_end"] = datetime(2026, 12, 23, tzinfo=timezone.utc)
    assert pie.record_id_for(**base) != pie.record_id_for(**changed)


# -----------------------------------------------------------------------------
# Research/production parity
# -----------------------------------------------------------------------------

def test_parity_two_stage_matches_research_module():
    """Prospective apply_two_stage_research must return identical output
    to the research module's apply_two_stage for the same inputs."""
    from backtest.two_stage_framework import apply_two_stage as research_apply
    ts = {
        "stage1_w": [0.3, 0.1], "stage1_b": 0.2,
        "stage2_w": [0.4, -0.2], "stage2_b": -0.1, "stage2_res_std": 1.2,
    }
    feats = {"log_ens_mean": 0.3, "sqrt_ens_spread": 0.2}
    r1 = pie.apply_two_stage_research(feats, ts)
    r2 = research_apply(feats, ts)
    assert r1 == r2  # parity: literally the same function


def test_parity_csg_matches_research_module():
    from backtest.csg_emos_v2 import _apply_csg_v2 as research_csg
    csg = {"a0": 0.0, "a1": 1.0, "b0": 0.1, "b1": 0.5, "delta": 0.5}
    feats = {"sqrt_ens_mean": 0.5, "ens_spread": 0.1}
    d1 = pie.apply_csg_v2_research(feats, csg)
    d2 = research_csg(feats, (0.0, 1.0, 0.1, 0.5), delta=0.5)
    for T in pie.THRESHOLDS:
        assert abs(d1.p_exceed(T) - d2.p_exceed(T)) < 1e-12


def test_parity_coherence_uses_research_isotonic():
    """Use the research isotonic function directly — no local
    cumulative-minimum variant."""
    from backtest.rich_spatial_regularized_v2 import (
        _enforce_coherent_exceedance as research_iso,
    )
    pre = {0.10: 0.3, 0.25: 0.6, 0.50: 0.2}
    research_out = research_iso({T: [p] for T, p in pre.items()})
    prod_out = pie.enforce_coherent_exceedance(pre)
    for T in pre:
        assert abs(prod_out[T] - research_out[T][0]) < 1e-12


# -----------------------------------------------------------------------------
# Archive deduplication
# -----------------------------------------------------------------------------

def test_append_records_dedup(tmp_path, monkeypatch):
    """Appending the SAME record twice must not create duplicates."""
    archive = tmp_path / "pr.jsonl"
    monkeypatch.setattr(pie, "ARCHIVE_PATH", archive)
    rec = {"record_id": "ABCDEF123456", "station_id": "CMH",
            "probability": 0.5}
    assert pie.append_records([rec]) == 1
    # Re-append same record → 0 new
    assert pie.append_records([rec]) == 0
    with archive.open() as f:
        lines = [l for l in f if l.strip()]
    assert len(lines) == 1


def test_append_records_only_writes_new(tmp_path, monkeypatch):
    archive = tmp_path / "pr.jsonl"
    monkeypatch.setattr(pie, "ARCHIVE_PATH", archive)
    r1 = {"record_id": "AAA", "x": 1}
    r2 = {"record_id": "BBB", "x": 2}
    pie.append_records([r1])
    assert pie.append_records([r1, r2]) == 1
    with archive.open() as f:
        ids = [json.loads(l)["record_id"] for l in f if l.strip()]
    assert ids == ["AAA", "BBB"]


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

def test_min_ensemble_members_matches_frozen_calibration():
    """MIN_ENSEMBLE_MEMBERS must be >= 20 (two-stage min) and <= 31 (expected).
    Documented contract with csg_emos_v2 and two_stage_framework fits."""
    assert 20 <= pie.MIN_ENSEMBLE_MEMBERS <= 31


def test_expected_ensemble_members_is_31():
    assert pie.EXPECTED_ENSEMBLE_MEMBERS == 31

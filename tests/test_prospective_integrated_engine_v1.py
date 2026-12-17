"""Regression tests for prospective_integrated_engine_v1.py."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import prospective_integrated_engine_v1 as pie


def test_sigmoid_and_normal_cdf():
    assert abs(pie._sigmoid(0.0) - 0.5) < 1e-6
    assert abs(pie._normal_cdf(0.0) - 0.5) < 1e-6
    assert pie._sigmoid(10) > 0.99
    assert pie._normal_cdf(-5.0) < 0.001


def test_enforce_coherent_fixes_violation():
    pre = {0.10: 0.3, 0.25: 0.5, 0.50: 0.2}
    post = pie._enforce_coherent(pre)
    assert post[0.10] >= post[0.25] >= post[0.50]


def test_features_for_station_populates_core_keys():
    f = pie.features_for_station(
        "CMH", datetime(2026, 12, 20, tzinfo=timezone.utc),
        ens_totals_in=[0.0, 0.1, 0.2, 0.0],
        nearest_in=0.05,
    )
    for k in ("ens_mean", "log_ens_mean", "sqrt_ens_mean",
                "ens_spread", "sqrt_ens_spread", "nearest", "log_nearest"):
        assert k in f


def test_features_for_station_empty_ensemble_zero_mean():
    """No GEFS members → ens_mean=0."""
    f = pie.features_for_station(
        "CMH", datetime(2026, 12, 20, tzinfo=timezone.utc),
        ens_totals_in=[], nearest_in=0.05,
    )
    assert f["ens_mean"] == 0.0
    assert abs(f["sqrt_ens_mean"] - math.sqrt(1e-3)) < 1e-6


def test_features_for_station_with_neighborhood_adds_spatial_keys():
    f = pie.features_for_station(
        "CMH", datetime(2026, 12, 20, tzinfo=timezone.utc),
        ens_totals_in=[0.1],
        nearest_in=0.05,
        neighborhood_values_in=[0.0, 0.05, 0.15, 0.6, 1.2],
    )
    # p_above_0_10: 3 of 5 cells >= 0.10 → 0.6
    assert abs(f["p_above_0_10"] - 0.6) < 1e-9
    # p_above_0_50: 2 of 5 cells >= 0.50 → 0.4
    assert abs(f["p_above_0_50"] - 0.4) < 1e-9
    # footprint_frac aliases present
    assert "footprint_frac_0_10" in f
    assert "footprint_frac_0_50" in f


def test_apply_two_stage_returns_probabilities_in_unit_interval():
    ts = {
        "stage1_w": [1.0, 0.0], "stage1_b": 0.0,
        "stage2_w": [1.0, 0.0], "stage2_b": 0.0, "stage2_res_std": 1.0,
        "feature_names": ["log_ens_mean", "sqrt_ens_spread"],
    }
    out = pie._apply_two_stage(
        {"log_ens_mean": 0.0, "sqrt_ens_spread": 0.1}, ts)
    assert 0.0 <= out["p_wet"] <= 1.0
    for T in pie.THRESHOLDS:
        assert 0.0 <= out[T] <= 1.0


def test_apply_spatial_rejects_missing_feature():
    models = [{
        "group":              "point_plus_footprint",
        "threshold":          0.10,
        "feature_names":      ["x"],
        "standardize_means":  [0.0],
        "standardize_stds":   [1.0],
        "weights":            [1.0],
        "bias":               0.0,
    }]
    assert pie._apply_spatial({}, "point_plus_footprint", 0.10, models) is None


def test_engine_predictions_without_spatial_uses_csg_and_ts():
    frozen = {
        "two_stage": {
            "stage1_w": [0.5, 0.0], "stage1_b": 0.0,
            "stage2_w": [0.5, 0.0], "stage2_b": -1.0, "stage2_res_std": 1.0,
            "feature_names": ["log_ens_mean", "sqrt_ens_spread"],
        },
        "csg_emos_v2": {
            "a0": 0.0, "a1": 1.0, "b0": 0.1, "b1": 0.5, "delta": 0.5,
            "feature_names": ["sqrt_ens_mean", "ens_spread"],
        },
        "spatial_models": [],
    }
    feats = pie.features_for_station(
        "CMH", datetime(2026, 12, 20, tzinfo=timezone.utc),
        ens_totals_in=[0.1, 0.2, 0.3], nearest_in=0.1,
    )
    out = pie.engine_predictions(feats, frozen)
    assert len(out) == 4  # all four thresholds
    # Coherence
    ordered = sorted(out.keys())
    for i in range(len(ordered) - 1):
        assert out[ordered[i]] >= out[ordered[i + 1]] - 1e-9


def test_issue_records_rejects_cycle_whose_valid_end_in_past():
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    past = now - timedelta(hours=48)
    frozen = {"engine_version": "ipe_v1", "component_versions": {}}
    with pytest.raises(ValueError, match="prospective"):
        pie.issue_records("CMH", past, now, features={}, frozen=frozen)


def test_issue_records_rejects_cycle_whose_pub_is_future():
    now = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)
    future = now + timedelta(hours=2)
    frozen = {"engine_version": "ipe_v1", "component_versions": {}}
    with pytest.raises(ValueError, match="publication"):
        pie.issue_records("CMH", future, now, features={}, frozen=frozen)


def test_issue_records_shape_when_frozen_present():
    FROZEN = Path(__file__).resolve().parent.parent / "backtest" / "frozen_engine_v1_components.json"
    if not FROZEN.exists():
        pytest.skip("frozen engine components not committed")
    frozen = pie.load_frozen()
    now = datetime.now(timezone.utc)
    cycle = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    feats = pie.features_for_station(
        "CMH", cycle, ens_totals_in=[0.0] * 10, nearest_in=0.0,
    )
    records = pie.issue_records("CMH", cycle, now, feats, frozen)
    assert records
    for r in records:
        assert r["variant_id"] == "integrated_engine_v1"
        assert r["family"] == "independent"
        assert r["coherent_exceedance"] is True
        assert 0.0 <= r["probability"] <= 1.0
        assert r["exceedance_threshold_in"] in pie.THRESHOLDS

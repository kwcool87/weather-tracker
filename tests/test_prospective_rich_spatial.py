"""Regression tests for prospective_rich_spatial.py."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import prospective_rich_spatial as prs


def test_sigmoid_properties():
    assert abs(prs._sigmoid(0.0) - 0.5) < 1e-6
    assert prs._sigmoid(10) > 0.99
    assert prs._sigmoid(-10) < 0.01


def test_compute_neighborhood_features_basic():
    vals = [0.05, 0.15, 0.30, 0.60, 1.20]
    dists = [1.0, 5.0, 10.0, 20.0, 40.0]  # nearest is vals[0]
    feats = prs.compute_neighborhood_features(vals, dists)
    assert feats["nearest"] == 0.05
    assert abs(feats["log_nearest"] - math.log(0.05 + prs.EPS)) < 1e-9
    # Threshold 0.10: 4 of 5 cells exceed → 0.8
    assert abs(feats["p_above_0_10"] - 0.8) < 1e-9
    assert abs(feats["footprint_frac_0_10"] - 0.8) < 1e-9
    # Threshold 0.50: 2 of 5 (0.60, 1.20) → 0.4
    assert abs(feats["p_above_0_50"] - 0.4) < 1e-9
    assert abs(feats["footprint_frac_0_50"] - 0.4) < 1e-9
    # Threshold 1.00: 1 of 5 → 0.2
    assert abs(feats["p_above_1_00"] - 0.2) < 1e-9


def test_compute_neighborhood_features_empty_raises():
    with pytest.raises(ValueError):
        prs.compute_neighborhood_features([], [])


def test_compute_neighborhood_features_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        prs.compute_neighborhood_features([0.1], [1.0, 2.0])


def test_apply_frozen_model_perfect_null():
    """Zero weights + zero bias → sigmoid(0) = 0.5 regardless of features."""
    model = {
        "feature_names":      ["log_nearest", "nearest"],
        "standardize_means":  [0.0, 0.0],
        "standardize_stds":   [1.0, 1.0],
        "weights":            [0.0, 0.0],
        "bias":               0.0,
    }
    feats = {"log_nearest": 2.0, "nearest": 0.1}
    assert abs(prs.apply_frozen_model(model, feats) - 0.5) < 1e-9


def test_apply_frozen_model_positive_weight_on_log_nearest():
    """Positive weight on log_nearest → higher nearest → higher probability."""
    model = {
        "feature_names":      ["log_nearest"],
        "standardize_means":  [0.0],
        "standardize_stds":   [1.0],
        "weights":            [1.0],
        "bias":               0.0,
    }
    low = prs.apply_frozen_model(model, {"log_nearest": -5.0})
    high = prs.apply_frozen_model(model, {"log_nearest": +5.0})
    assert high > low
    assert low < 0.1
    assert high > 0.9


def test_apply_frozen_model_rejects_mismatched_dims():
    model = {
        "feature_names":      ["a", "b"],
        "standardize_means":  [0.0],  # wrong length
        "standardize_stds":   [1.0, 1.0],
        "weights":            [0.0, 0.0],
        "bias":               0.0,
    }
    with pytest.raises(ValueError):
        prs.apply_frozen_model(model, {"a": 0, "b": 0})


def test_enforce_coherent_exceedance_fixes_violation():
    pre = {0.10: 0.3, 0.25: 0.5, 0.50: 0.2}
    post = prs.enforce_coherent_exceedance(pre)
    assert post[0.10] >= post[0.25] >= post[0.50]
    # Running-min: 0.3 → 0.3 → 0.2
    assert post[0.10] == 0.3
    assert post[0.25] == 0.3
    assert post[0.50] == 0.2


def test_enforce_coherent_exceedance_preserves_coherent():
    pre = {0.10: 0.8, 0.25: 0.5, 0.50: 0.2, 1.00: 0.05}
    post = prs.enforce_coherent_exceedance(pre)
    assert post == pre


def test_spatial_records_for_station_rejects_non_prospective():
    """valid_end in the past → ValueError."""
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    past = now - timedelta(hours=48)
    with pytest.raises(ValueError, match="prospective"):
        prs.spatial_records_for_station(
            "CMH", past, now,
            neighborhood_values_in=[0.0] * 10,
            distances_km=[float(i) for i in range(10)],
        )


def test_spatial_records_for_station_rejects_future_publication():
    now = datetime(2026, 12, 20, 0, tzinfo=timezone.utc)
    # cycle publication would be future
    fut = now + timedelta(hours=2)
    with pytest.raises(ValueError, match="publication"):
        prs.spatial_records_for_station(
            "CMH", fut, now,
            neighborhood_values_in=[0.0] * 10,
            distances_km=[float(i) for i in range(10)],
        )


def test_spatial_records_for_station_emits_records_per_group_threshold(tmp_path, monkeypatch):
    """Smoke test: real frozen file + synthesized neighborhood → records."""
    from backtest.scientific_verification import source_availability_utc
    # Use the actual committed frozen file
    FROZEN = Path(__file__).resolve().parent.parent / "backtest" / "frozen_rich_spatial_models.json"
    if not FROZEN.exists():
        pytest.skip("frozen models not committed")
    monkeypatch.setattr(prs, "FROZEN_PATH", FROZEN)

    # Construct a cycle that's already published and whose valid period
    # is still future. Use a cycle time 2 hours ago (pub lag = 60 min, so
    # pub was 1h ago; valid_end = cycle + 24h = future).
    now = datetime.now(timezone.utc)
    cycle = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    vals = [0.01] * 20
    dists = [float(i) for i in range(20)]
    records = prs.spatial_records_for_station(
        "CMH", cycle, now, vals, dists)
    assert records
    # Each record has the expected top-level keys
    for r in records:
        assert r["variant_id"].startswith("rich_spatial_")
        assert r["algorithm_version"] == "v2-pr146-corrections"
        assert 0 <= r["probability"] <= 1
        assert r["exceedance_threshold_in"] in (0.10, 0.25, 0.50, 1.00)
        assert r["coherent_exceedance"] is True
        assert r["valid_period_hours"] == 24.0
        assert r["family"] == "independent"

    # Coherence check inside each group
    from collections import defaultdict
    by_group = defaultdict(list)
    for r in records:
        by_group[r["variant_id"]].append(r)
    for group, rs in by_group.items():
        rs.sort(key=lambda r: r["exceedance_threshold_in"])
        prev = 1.1
        for r in rs:
            assert r["probability"] <= prev + 1e-9, \
                f"coherence violated in {group} at threshold {r['exceedance_threshold_in']}"
            prev = r["probability"]

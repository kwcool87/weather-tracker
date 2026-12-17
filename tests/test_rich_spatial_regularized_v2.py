"""Regression tests for backtest/rich_spatial_regularized_v2.py — the
directive #4 integrity corrections."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from backtest.rich_spatial_regularized_v2 import (
    _accumulate_hourly,
    _enforce_coherent_exceedance,
    _fit_logistic_l2,
    _n_incoherent_samples,
    _feature_vector,
    FRACTION_FEATURES_FOR,
    BASE_LOG_KEY,
    FROZEN_GROUPS,
)


def test_accumulate_hourly_complete_window_sums_correctly():
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.1,
        datetime(2026, 11, 1, 2, tzinfo=timezone.utc): 0.2,
        datetime(2026, 11, 1, 3, tzinfo=timezone.utc): 0.0,
    }
    start = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 1, 3, tzinfo=timezone.utc)
    total, have, expected = _accumulate_hourly(obs, start, end)
    assert have == 3
    assert expected == 3
    assert abs(total - 0.3) < 1e-6


def test_accumulate_hourly_missing_hour_returns_none():
    """One missing hour → function returns None (no silent zero)."""
    obs = {
        datetime(2026, 11, 1, 1, tzinfo=timezone.utc): 0.1,
        # hour 2 missing
        datetime(2026, 11, 1, 3, tzinfo=timezone.utc): 0.0,
    }
    start = datetime(2026, 11, 1, 0, tzinfo=timezone.utc)
    end = datetime(2026, 11, 1, 3, tzinfo=timezone.utc)
    total, have, expected = _accumulate_hourly(obs, start, end)
    assert total is None
    assert have == 2
    assert expected == 3


def test_enforce_coherent_exceedance_fixes_monotonic_violation():
    """If P(≥0.10) < P(≥0.25), isotonic projection should flip."""
    pre = {0.10: [0.3], 0.25: [0.5], 0.50: [0.2]}
    post = _enforce_coherent_exceedance(pre)
    # P(≥0.10) must be >= P(≥0.25) >= P(≥0.50)
    assert post[0.10][0] >= post[0.25][0] >= post[0.50][0]


def test_enforce_coherent_exceedance_preserves_already_coherent():
    pre = {0.10: [0.6], 0.25: [0.4], 0.50: [0.2]}
    post = _enforce_coherent_exceedance(pre)
    assert post[0.10][0] == 0.6
    assert post[0.25][0] == 0.4
    assert post[0.50][0] == 0.2


def test_n_incoherent_samples_counts_violations():
    probs = {0.10: [0.3, 0.6], 0.25: [0.5, 0.4], 0.50: [0.2, 0.3]}
    # sample 0: 0.10=0.3 < 0.25=0.5 → violation
    # sample 1: 0.10=0.6 > 0.25=0.4 > 0.50=0.3 → OK
    assert _n_incoherent_samples(probs) == 1


def test_frozen_groups_includes_both_pr145_winners():
    """Directive: freeze fractions and footprint for prospective issuance."""
    assert "point_plus_fractions" in FROZEN_GROUPS
    assert "point_plus_footprint" in FROZEN_GROUPS


def test_feature_vector_v2_rejects_other_groups():
    """v2 only supports frozen groups; distance/variability/combined removed."""
    preds = {
        "nearest": 0.05,
        BASE_LOG_KEY: math.log(0.051),
        "footprint_frac_0_10": 0.1,
        "footprint_frac_0_50": 0.0,
        "p_above_0_10": 0.2,
        "p_above_0_25": 0.1,
        "p_above_0_50": 0.0,
        "p_above_1_00": 0.0,
        "stdev_in": 0.01,
        "range_in": 0.02,
        "dist_to_sig_km": 50.0,
        "dist_to_heavy_km": 50.0,
    }
    with pytest.raises(ValueError, match="unknown group"):
        _feature_vector(preds, 0.10, "point_plus_distance")
    with pytest.raises(ValueError, match="unknown group"):
        _feature_vector(preds, 0.10, "point_plus_variability")
    with pytest.raises(ValueError, match="unknown group"):
        _feature_vector(preds, 0.10, "combined")


def test_frozen_model_file_exists_after_run():
    """Running the driver writes the frozen models file (smoke)."""
    # Path reference — the test does not re-run the full pipeline
    from backtest.rich_spatial_regularized_v2 import FROZEN_MODEL_PATH
    if not FROZEN_MODEL_PATH.exists():
        pytest.skip("frozen models not yet generated in this environment")
    j = json.loads(FROZEN_MODEL_PATH.read_text())
    assert isinstance(j, list)
    assert all("feature_names" in m for m in j)
    assert all("weights" in m for m in j)
    assert all("bias" in m for m in j)
    assert all("standardize_means" in m for m in j)
    assert all("standardize_stds" in m for m in j)
    assert all(m["frozen_version"] == "v2-pr146-corrections" for m in j)

"""Regression tests for backtest/rich_spatial_regularized.py."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from backtest.rich_spatial_regularized import (
    GROUPS,
    FRACTION_FEATURES_FOR,
    RADIUS_KM,
    BASE_LOG_KEY,
    _feature_vector,
    _fit_logistic_l2,
    _fit_standardize,
    _apply_standardize,
    _predict_logistic,
    _augment_samples_with_group_predictions,
)
from backtest.scientific_verification import MatchedSample


def _preds_fixture(nearest: float, dist_sig: float = 50.0, dist_heavy: float = 50.0) -> dict:
    return {
        "nearest": nearest,
        BASE_LOG_KEY: math.log(nearest + 1e-3),
        "stdev_in": 0.05,
        "range_in": 0.1,
        "dist_to_sig_km": dist_sig,
        "dist_to_heavy_km": dist_heavy,
        "footprint_frac_0_10": 0.3,
        "footprint_frac_0_50": 0.1,
        "p_above_0_10": 0.6,
        "p_above_0_25": 0.4,
        "p_above_0_50": 0.2,
        "p_above_1_00": 0.05,
    }


def test_feature_vector_point_only_dimensionality():
    """point_only always 2 features regardless of threshold."""
    for T in (0.10, 0.25, 0.50, 1.00):
        v = _feature_vector(_preds_fixture(0.1), T, "point_only")
        assert len(v) == 2, f"point_only should have 2 features at T={T}"


def test_feature_vector_point_plus_fractions_picks_right_threshold():
    """point_plus_fractions uses the threshold-matched p_above_* column."""
    preds = _preds_fixture(0.1)
    for T, expected_key in FRACTION_FEATURES_FOR.items():
        v = _feature_vector(preds, T, "point_plus_fractions")
        assert len(v) == 3
        # The third element must be the matching p_above_X value
        assert v[2] == preds[expected_key]


def test_feature_vector_combined_dimensionality():
    """combined features = log_nearest + nearest + fraction + 2 dist + 2 var + 2 footprint = 9."""
    for T in (0.10, 0.25, 0.50, 1.00):
        v = _feature_vector(_preds_fixture(0.1), T, "combined")
        assert len(v) == 9


def test_feature_vector_unknown_group_raises():
    with pytest.raises(ValueError, match="unknown group"):
        _feature_vector(_preds_fixture(0.1), 0.10, "no_such_group")


def test_fit_logistic_l2_refuses_too_few_samples():
    """Must raise rather than training on <MIN_TRAIN_SAMPLES."""
    X = [[1.0, 2.0] for _ in range(10)]
    y = [0, 1] * 5
    with pytest.raises(RuntimeError, match="requires n>="):
        _fit_logistic_l2(X, y)


def test_fit_logistic_l2_learns_separable_signal():
    """Smoke test: a cleanly separable 1D signal should flip the sign of weight."""
    # Feature 0 > 0 → class 1, feature 0 < 0 → class 0
    X = []
    y = []
    for i in range(100):
        v = (i - 50) / 25.0  # range -2..2
        X.append([v, 0.0])
        y.append(1 if v > 0 else 0)
    means, stds = _fit_standardize(X)
    Xs = _apply_standardize(X, means, stds)
    w, b = _fit_logistic_l2(Xs, y, l2=0.01, epochs=300)
    # Positive weight on feature 0
    assert w[0] > 0.5, f"expected positive weight on signal feature, got {w[0]}"


def test_predict_logistic_returns_values_in_unit_interval():
    X = [[0.5, -0.3], [1.2, 0.4], [-0.8, 0.9]]
    w = [0.2, -0.1]
    b = 0.05
    probs = _predict_logistic(X, w, b)
    assert all(0.0 <= p <= 1.0 for p in probs)


def _make_sample(station: str, target_date: str, nearest: float, observed: float) -> MatchedSample:
    y, m, d = (int(x) for x in target_date.split("-"))
    issuance_utc = datetime(y, m, d, 1, tzinfo=timezone.utc)
    valid_start = datetime(y, m, d, 5, tzinfo=timezone.utc)  # ET-midnight = 05Z
    valid_end = valid_start + timedelta(hours=24)
    return MatchedSample(
        issuance_utc=issuance_utc,
        station=station,
        target_date=target_date,
        valid_start_utc=valid_start,
        valid_end_utc=valid_end,
        forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
        source_inits={"hrrr": issuance_utc - timedelta(hours=1)},
        predictions=_preds_fixture(nearest),
        observed=observed,
        partition="TRAIN" if target_date < "2026-10-01" else "DEV_fall2026",
        hourly_complete=True,
        meta={},
    )


def test_augment_samples_adds_one_prediction_per_group():
    """Augmentation attaches rich_<T>_<group> predictions WITHOUT losing originals."""
    train = [_make_sample("CMH", f"2026-01-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(28)] + \
             [_make_sample("CMH", f"2026-02-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(28)] + \
             [_make_sample("DAY", f"2026-03-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(20)]
    dev = [_make_sample("CMH", f"2026-10-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
            for i in range(20)]
    new_train, new_dev = _augment_samples_with_group_predictions(
        train, dev, threshold=0.10, l2=0.1)
    # Every original key still present
    for s_new, s_old in zip(new_train, train):
        for k, v in s_old.predictions.items():
            assert s_new.predictions.get(k) == v
    # Each group added (naming pattern)
    key_prefix = "rich_0_1"
    for s in new_train + new_dev:
        for group in GROUPS:
            key = f"{key_prefix}_{group}"
            assert key in s.predictions
            v = s.predictions[key]
            assert 0.0 <= v <= 1.0


def test_augment_samples_fit_only_uses_train():
    """TRAIN-only fit: same TRAIN + different DEV should give identical TRAIN predictions."""
    train = [_make_sample("CMH", f"2026-01-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(28)] + \
             [_make_sample("CMH", f"2026-02-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(28)] + \
             [_make_sample("DAY", f"2026-03-{i+1:02d}", 0.05 + 0.01 * i, 1.0 if i % 2 else 0.0)
              for i in range(20)]
    dev1 = [_make_sample("CMH", f"2026-10-{i+1:02d}", 0.2, 1.0) for i in range(10)]
    dev2 = [_make_sample("DAY", f"2026-11-{i+1:02d}", 0.9, 0.0) for i in range(10)]
    t1, _ = _augment_samples_with_group_predictions(train, dev1, 0.10, l2=0.1)
    t2, _ = _augment_samples_with_group_predictions(train, dev2, 0.10, l2=0.1)
    # Same TRAIN model → same TRAIN predictions
    for s1, s2 in zip(t1, t2):
        for group in GROUPS:
            k = f"rich_0_1_{group}"
            assert s1.predictions[k] == s2.predictions[k], \
                f"TRAIN prediction for {group} differs across DEV sets"

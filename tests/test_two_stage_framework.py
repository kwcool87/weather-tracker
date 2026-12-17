"""Regression tests for backtest/two_stage_framework.py."""
from __future__ import annotations

import math
import pytest

from backtest.two_stage_framework import (
    _sigmoid,
    _normal_cdf,
    _fit_logistic_l2,
    _fit_linear_l2,
    apply_two_stage,
    fit_two_stage,
    STAGE_FEATURES,
    MIN_TRAIN_SAMPLES,
    MIN_WET_TRAIN_SAMPLES,
    THRESHOLDS,
    WET_THRESHOLD,
)
from backtest.scientific_verification import MatchedSample


def test_sigmoid_properties():
    assert abs(_sigmoid(0.0) - 0.5) < 1e-6
    assert _sigmoid(10) > 0.99
    assert _sigmoid(-10) < 0.01


def test_normal_cdf_properties():
    assert abs(_normal_cdf(0.0) - 0.5) < 1e-6
    assert _normal_cdf(-5.0) < 0.001
    assert _normal_cdf(5.0) > 0.999


def test_fit_logistic_refuses_too_few():
    with pytest.raises(RuntimeError, match="fit_logistic"):
        _fit_logistic_l2([[0.1, 0.2]] * 10, [0] * 10)


def test_fit_logistic_learns_signal():
    import random
    rng = random.Random(0)
    X = []
    y = []
    for _ in range(100):
        a = rng.gauss(0, 1)
        X.append([a, 0.0])
        y.append(1 if a > 0 else 0)
    w, b = _fit_logistic_l2(X, y, l2=0.01)
    assert w[0] > 0.5


def test_fit_linear_returns_coefs():
    """y = 2*x + 1 with noise."""
    import random
    rng = random.Random(0)
    X = [[rng.uniform(-1, 1), 0.0] for _ in range(60)]
    y = [2 * x[0] + 1 + rng.gauss(0, 0.1) for x in X]
    w, b, res_std = _fit_linear_l2(X, y)
    assert abs(w[0] - 2.0) < 0.3
    assert abs(b - 1.0) < 0.3
    assert res_std < 0.3


def _make_sample(station: str, target_date: str,
                   log_mean: float, sqrt_spread: float, observed: float,
                   partition: str = "TRAIN") -> MatchedSample:
    from datetime import datetime, timedelta, timezone
    y, m, d = (int(x) for x in target_date.split("-"))
    issuance = datetime(y, m, d, 0, tzinfo=timezone.utc)
    valid_end = issuance + timedelta(hours=24)
    return MatchedSample(
        issuance_utc=issuance,
        station=station,
        target_date=target_date,
        valid_start_utc=issuance,
        valid_end_utc=valid_end,
        forecast_lead_h=24.0,
        source_inits={"gefs_ensemble": issuance - timedelta(hours=4)},
        predictions={
            "ens_mean":         math.exp(log_mean) - 1e-3,
            "log_ens_mean":     log_mean,
            "sqrt_ens_spread":  sqrt_spread,
        },
        observed=observed,
        partition=partition,
        hourly_complete=True,
        meta={},
    )


def test_fit_two_stage_requires_wet_train():
    """All-dry training must raise."""
    samples = [_make_sample("CMH", f"2026-01-{(i % 28)+1:02d}",
                              -2.0, 0.1, 0.0) for i in range(60)]
    with pytest.raises(RuntimeError, match="no wet"):
        fit_two_stage(samples)


def test_fit_two_stage_requires_min_wet():
    """<MIN_WET_TRAIN_SAMPLES wet samples must raise."""
    samples = []
    for i in range(55):
        samples.append(_make_sample("CMH", f"2026-01-{(i % 28)+1:02d}",
                                      -2.0, 0.1, 0.0))
    for i in range(5):
        samples.append(_make_sample("DAY", f"2026-02-{(i % 28)+1:02d}",
                                      0.5, 0.3, 0.2))
    with pytest.raises(RuntimeError, match="wet samples"):
        fit_two_stage(samples)


def test_fit_two_stage_completes_on_sufficient():
    """Fabricate enough samples so TRAIN has ≥ MIN_WET_TRAIN_SAMPLES wet rows."""
    import random
    rng = random.Random(0)
    samples = []
    # 30 wet + 50 dry = 80 total; well above thresholds
    for i in range(30):
        lm = rng.uniform(-1.5, 1.0)
        sp = max(0.01, rng.uniform(0.01, 0.4))
        obs = max(0.02, math.exp(lm) + rng.gauss(0.0, 0.1))
        samples.append(_make_sample("CMH", f"2026-01-{(i % 28)+1:02d}",
                                      lm, sp, obs))
    for i in range(50):
        samples.append(_make_sample("DAY", f"2026-02-{(i % 28)+1:02d}",
                                      -3.0, 0.05, 0.0))
    coefs = fit_two_stage(samples)
    assert "stage1_w" in coefs
    assert "stage2_w" in coefs
    assert coefs["n_wet_train"] >= MIN_WET_TRAIN_SAMPLES


def test_apply_two_stage_higher_mean_higher_p_wet():
    """Positive stage1 weight on log_ens_mean."""
    coefs = {
        "stage1_w": [1.0, 0.0], "stage1_b": 0.0,
        "stage2_w": [1.0, 0.0], "stage2_b": 0.0, "stage2_res_std": 1.0,
    }
    low = apply_two_stage({"log_ens_mean": -5.0, "sqrt_ens_spread": 0.1}, coefs)
    high = apply_two_stage({"log_ens_mean": +5.0, "sqrt_ens_spread": 0.1}, coefs)
    assert high["p_wet"] > low["p_wet"]
    for T in THRESHOLDS:
        tk = str(T).replace(".", "_")
        assert high[f"p_exceed_{tk}"] >= low[f"p_exceed_{tk}"]


def test_apply_two_stage_all_in_unit_interval():
    coefs = {
        "stage1_w": [0.5, 0.2], "stage1_b": 0.1,
        "stage2_w": [0.3, -0.1], "stage2_b": -0.5, "stage2_res_std": 1.0,
    }
    r = apply_two_stage({"log_ens_mean": 0.0, "sqrt_ens_spread": 0.2}, coefs)
    assert 0.0 <= r["p_wet"] <= 1.0
    for T in THRESHOLDS:
        tk = str(T).replace(".", "_")
        assert 0.0 <= r[f"p_exceed_{tk}"] <= 1.0


def test_stage_features_consistent():
    """Feature names must line up with stage1_w / stage2_w dimensions."""
    assert len(STAGE_FEATURES) == 2


def test_thresholds_matches_other_modules():
    for T in (0.10, 0.25, 0.50, 1.00):
        assert T in THRESHOLDS

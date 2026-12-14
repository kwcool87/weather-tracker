"""
Regression tests for conditional_bias.py.

Verifies the ridge fit recovers a known linear relationship, that the
apply path handles missing predictors gracefully, and that the engine's
compute_skill now populates cond_bias_beta under the expected N guard.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import conditional_bias as cb
import forecast_engine as fe


def test_fit_ridge_recovers_known_relationship():
    """If true bias = 2 + 3*cloud + 0*season, ridge should recover ≈ (2,3,0,0)."""
    import random
    rng = random.Random(0)
    X, y = [], []
    for _ in range(200):
        c = rng.random()
        ss = rng.uniform(-1, 1)
        cs = rng.uniform(-1, 1)
        true = 2 + 3 * c + 0 * ss + 0 * cs
        noise = rng.gauss(0, 0.5)
        X.append([c, ss, cs])
        y.append(true + noise)
    beta = cb.fit_ridge(X, y, lam=0.1)
    assert beta is not None
    # intercept close to 2, cloud slope close to 3, season near 0
    assert abs(beta[0] - 2.0) < 0.3, f"intercept {beta[0]} far from 2"
    assert abs(beta[1] - 3.0) < 0.5, f"cloud slope {beta[1]} far from 3"
    assert abs(beta[2]) < 0.5, f"sin slope {beta[2]} should be near 0"
    assert abs(beta[3]) < 0.5, f"cos slope {beta[3]} should be near 0"


def test_fit_ridge_returns_none_on_degenerate():
    """Empty data → None."""
    assert cb.fit_ridge([], []) is None


def test_compute_predictors_handles_missing_cloud():
    """Missing cloud should fall back to 0.5, not crash."""
    xs = cb.compute_predictors({"target_date": "2026-06-15"})  # no cloud_cover
    assert xs is not None
    assert abs(xs[0] - 0.5) < 1e-9, "missing cloud should prior to 0.5"


def test_compute_predictors_rejects_bad_date():
    """Bad target_date → None."""
    assert cb.compute_predictors({"target_date": "not-a-date", "cloud_cover": 50}) is None
    assert cb.compute_predictors({}) is None


def test_apply_conditional_bias_matches_manual_math():
    beta = [2.0, 3.0, 0.1, -0.2]
    # cloud=0.4, target doy-ish produces specific sin/cos
    row = {"target_date": "2026-03-21", "cloud_cover": 40}  # vernal equinox ~day 80
    xs = cb.compute_predictors(row)
    expected = beta[0] + sum(b * x for b, x in zip(beta[1:], xs))
    assert abs(cb.apply_conditional_bias(beta, row) - expected) < 1e-9


def test_compute_skill_populates_cond_bias_beta_when_enough_samples():
    """compute_skill should fit a ridge for (source, lead, var) with >= MIN_COND_N rows."""
    forecasts = []
    actuals = {}
    import random
    rng = random.Random(42)
    for i in range(80):
        d = (f"2026-06-{i+1:02d}" if i < 30
             else f"2026-07-{i-29:02d}" if i < 61
             else f"2026-08-{i-60:02d}")
        obs_low = 50 + rng.uniform(-3, 3)
        cloud = rng.uniform(0, 100)
        # True bias = 1 + 4*(cloud/100)  —  biased proportional to cloud
        fcst = obs_low + 1 + 4 * (cloud / 100) + rng.gauss(0, 0.5)
        forecasts.append({
            "source": "om_gfs", "logged_date": d, "target_date": d,
            "lead_days": 1, "low": fcst, "cloud_cover": cloud,
        })
        actuals[d] = {"low": obs_low, "precip_amount": 0.0}
    st = fe.compute_skill(forecasts, actuals, training_cutoff="2026-12-01")
    rec = st.get(("om_gfs", 1, "low"))
    assert rec is not None
    assert rec["cond_bias_beta"] is not None, "ridge should have fit with 80 samples"
    assert rec["cond_n"] == 80
    # Cloud slope should be positive and non-trivial
    beta = rec["cond_bias_beta"]
    assert len(beta) == 4, f"expected (intercept, cloud, sin, cos); got {beta}"
    assert beta[1] > 1.0, f"cloud slope {beta[1]} should be large positive, bias grew with cloud"


def test_compute_skill_cond_bias_none_below_threshold():
    """Below MIN_COND_N, cond_bias_beta stays None."""
    forecasts = []
    actuals = {}
    for i in range(5):     # fewer than MIN_COND_N
        d = f"2026-06-{i+1:02d}"
        forecasts.append({
            "source": "om_gfs", "logged_date": d, "target_date": d,
            "lead_days": 1, "low": 55, "cloud_cover": 30,
        })
        actuals[d] = {"low": 50, "precip_amount": 0.0}
    st = fe.compute_skill(forecasts, actuals, training_cutoff="2026-12-01")
    rec = st.get(("om_gfs", 1, "low"))
    assert rec is not None
    assert rec["cond_bias_beta"] is None, "should not fit a ridge from 5 points"


def test_v4_variant_exists_in_catalogue():
    names = {n for n, _, _ in fe.VARIANTS}
    assert "v4_condbias_ind" in names
    assert "v4_condbias_enh" in names

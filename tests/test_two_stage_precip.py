"""
Regression tests for backtest/two_stage_precip.py.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import two_stage_precip as ts


# ───── feature engineering ────────────────────────────────────────

def test_features_shape():
    f = ts._features(0.1, "2026-06-15")
    assert len(f) == 4
    assert f[0] == 1.0, "intercept missing"


def test_features_handle_zero_amount():
    """log(0 + 0.01) = log(0.01) ≈ -4.6, stable."""
    f = ts._features(0.0, "2026-06-15")
    assert math.isclose(f[1], math.log(0.01), abs_tol=1e-9)


def test_features_season_is_cyclic():
    """New Year's Day sin ≈ end of year sin."""
    _, _, s_jan, c_jan = ts._features(0.0, "2026-01-01")
    _, _, s_dec, c_dec = ts._features(0.0, "2026-12-31")
    assert abs(s_jan - s_dec) < 0.03, "season should be approximately continuous"
    assert abs(c_jan - c_dec) < 0.03


# ───── sigmoid / predict ─────────────────────────────────────────

def test_sigmoid_endpoints():
    assert ts._sigmoid(0) == 0.5
    assert ts._sigmoid(100) > 0.99
    assert ts._sigmoid(-100) < 0.01


# ───── logistic regression on linearly separable data ───────────

def test_fit_logistic_recovers_signal():
    """If y = 1 when forecast > 0.1, logistic should give a big positive slope."""
    import random
    rng = random.Random(42)
    X, y = [], []
    for _ in range(120):
        f = rng.uniform(0, 1)
        X.append(ts._features(f, "2026-06-15"))
        y.append(1 if f > 0.1 else 0)
    beta = ts.fit_logistic(X, y)
    assert beta is not None
    # Index 1 is the log(forecast) coefficient — should be strongly positive
    assert beta[1] > 1.0, f"forecast slope should be strongly positive: {beta}"


def test_fit_logistic_degenerate_all_wet():
    """All y=1 → logistic can't converge; expect fallback (None or finite)."""
    X = [ts._features(0.5, "2026-06-15") for _ in range(50)]
    y = [1] * 50
    beta = ts.fit_logistic(X, y)
    # Either None (rejected) or finite values (regularised)
    assert beta is None or all(abs(b) < 100 for b in beta)


def test_fit_logistic_returns_none_small_sample():
    X = [ts._features(0.1, "2026-06-15"), ts._features(0.2, "2026-06-15")]
    y = [0, 1]
    assert ts.fit_logistic(X, y) is None


# ───── amount regression ────────────────────────────────────────

def test_fit_log_amount_recovers_proportional_signal():
    """If observed amount ≈ forecast + noise on wet days, beta on log-f positive."""
    import random
    rng = random.Random(7)
    X, y = [], []
    for _ in range(80):
        f = rng.uniform(0.05, 2.0)
        X.append(ts._features(f, "2026-06-15"))
        y.append(f * rng.uniform(0.7, 1.3))
    beta = ts.fit_log_amount(X, y)
    assert beta is not None
    assert beta[1] > 0.5


# ───── compound forecast ────────────────────────────────────────

def test_compound_forecast_math():
    assert ts.compound_forecast(0.5, 0.2) == 0.1
    assert ts.compound_forecast(None, 0.2) is None


# ───── walk-forward driver ──────────────────────────────────────

def test_walk_forward_skips_below_min_train():
    """First ~min_train_n days produce no scored rows."""
    rows = [{"logged_date": f"2026-11-{d:02d}", "target_date": f"2026-11-{d:02d}",
             "lead_days": 0, "forecast_in": 0.1}
             for d in range(1, 11)]
    obs = {f"2026-11-{d:02d}": {"precip_in": 0.05} for d in range(1, 11)}
    scored = ts.walk_forward_two_stage(rows, obs, min_train_n=30)
    assert scored == [], "too few training rows should produce nothing"


def test_walk_forward_handles_missing_obs():
    """Days without obs are skipped, not crashed."""
    rows = [{"logged_date": "2026-11-01", "target_date": "2026-11-01",
             "lead_days": 0, "forecast_in": 0.5}]
    obs = {}   # no observations
    scored = ts.walk_forward_two_stage(rows, obs, min_train_n=1)
    assert scored == []

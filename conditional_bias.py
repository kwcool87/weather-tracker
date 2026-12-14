"""
conditional_bias.py — fit and apply per-source bias models that depend
on physically motivated atmospheric predictors available AT ISSUANCE.

Hypothesis (from the user directive): model errors are not constant but
depend on identifiable physical conditions. Clear nights have more
radiational cooling than cloudy nights, and most NWP models under-cool
on clear nights — so on nights when the forecast's own cloud cover is
low, we expect a bigger warm bias on the forecast low.

We fit per-(source, lead, variable) ridge regressions of the form

    signed_error_i = β₀ + β_cloud · cloud_i
                       + β_sin   · sin(2π · doy_i / 365.25)
                       + β_cos   · cos(2π · doy_i / 365.25)
                       + ε

using training data with target_date STRICTLY BEFORE the issuance date
(the same walk-forward cutoff the rest of the engine uses). The fitted
coefficients are returned in the skill table's `cond_bias_beta` field;
the apply function rebuilds the predictor vector from the forecast row
being blended and returns the conditional bias estimate.

Predictors are deliberately minimal:
  - cloud_cover from the source's OWN forecast (0-100 % scaled to 0-1).
    Predictor must be available at issuance; this value is in the raw
    forecast row.
  - season — sin/cos of day-of-year — captures both diurnal-amplitude
    seasonality (winter nights are longer, bigger cooling) and the
    classic warm-bias / cold-bias flip between seasons.

More predictors (model disagreement, dew point, pressure tendency) are
candidates for later experiments but require either extra fetch work or
access to other sources' forecasts in the compute path, which we defer.

Ridge regularisation λ = 1.0, intercept NOT penalised. This prevents the
coefficients from overfitting at low sample sizes; the intercept term
means the method reduces to "mean signed error" when β cloud/season ≈ 0.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Optional


FEATURE_NAMES = ("cloud", "season_sin", "season_cos")
MIN_COND_N = 60          # need this many usable training rows to bother fitting
RIDGE_LAMBDA = 1.0


def compute_predictors(forecast_row: dict) -> Optional[list[float]]:
    """
    Feature vector derived from the forecast row itself (available at
    issuance). Returns None if required fields are missing — caller
    should fall back to the unconditional-mean bias in that case.
    """
    cloud = forecast_row.get("cloud_cover")
    if cloud is None:
        # Some sources (NWS, HRRR) don't ship cloud_cover; fall back to the
        # "unknown — use 50%" prior rather than refusing to compute.
        cloud_n = 0.5
    else:
        cloud_n = max(0.0, min(100.0, float(cloud))) / 100.0

    target_date = forecast_row.get("target_date")
    if not target_date:
        return None
    try:
        d = date.fromisoformat(target_date)
    except ValueError:
        return None
    doy = d.timetuple().tm_yday
    sin_s = math.sin(2 * math.pi * doy / 365.25)
    cos_s = math.cos(2 * math.pi * doy / 365.25)
    return [cloud_n, sin_s, cos_s]


def fit_ridge(X: list[list[float]], y: list[float], lam: float = RIDGE_LAMBDA):
    """
    Ridge regression with intercept, intercept NOT penalised. X rows are
    feature vectors (without the intercept term — we prepend it here).
    Returns the full coefficient vector [intercept, β_1, ..., β_k] or
    None if degenerate.
    """
    if not X or not y or len(X) != len(y):
        return None
    import numpy as np
    k = len(X[0])
    Xa = np.array([[1.0, *row] for row in X])          # n × (k+1)
    ya = np.array(y)
    reg = np.eye(k + 1) * lam
    reg[0, 0] = 0.0                                     # don't penalise intercept
    gram = Xa.T @ Xa + reg
    try:
        beta = np.linalg.solve(gram, Xa.T @ ya)
    except np.linalg.LinAlgError:
        return None
    return [float(b) for b in beta]


def apply_conditional_bias(beta: list[float], forecast_row: dict) -> Optional[float]:
    """
    Compute β · [1, predictors] for the given forecast row. Returns None
    if predictors can't be built (caller should fall back to the
    unconditional bias).
    """
    xs = compute_predictors(forecast_row)
    if xs is None or beta is None or len(beta) != len(xs) + 1:
        return None
    return beta[0] + sum(b * x for b, x in zip(beta[1:], xs))

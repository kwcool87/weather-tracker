"""
two_stage_precip.py — two-stage precipitation model.

The temperature V1b bias correction that won on temperature is exactly
WRONG for precipitation: mean-signed-error subtraction overcorrects a
skewed, bounded-at-zero distribution. The standard statistical answer
is to decompose precipitation into two independent sub-problems:

  Stage 1 — OCCURRENCE: P(wet) = σ(β₀ + β · features)
    Logistic regression. Target: 1 if observed > threshold, else 0.
    Output: probability of measurable precipitation.

  Stage 2 — CONDITIONAL ACCUMULATION: amount | wet
    Simple linear regression on log(accum + 0.01) given features,
    then exp to recover a positive amount. Trained only on wet days.

Point forecast = P(wet) · E[accum | wet]  (compound expectation).

This is the deterministic simplification of what a Censored Shifted
Gamma EMOS does with an ensemble — a logistic-plus-gamma mixture. Our
version is for a single-member deterministic forecast; useful on its
own and a concrete building block toward the ensemble EMOS once GEFS
members are available.

Features used:
  - log(forecast_in + 0.01) — the model's own forecast amount is the
    most informative predictor of P(wet) and of E[amount | wet]
  - sin(2π · doy / 365.25), cos(...) — season (precipitation
    regime changes seasonally)

All fitting is walk-forward per issuance. Same training-cutoff
discipline the rest of the engine uses.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Sequence, Optional


# ───── feature engineering ───────────────────────────────────────────

def _season(target_date_iso: str) -> tuple[float, float]:
    d = date.fromisoformat(target_date_iso)
    doy = d.timetuple().tm_yday
    return (math.sin(2 * math.pi * doy / 365.25),
            math.cos(2 * math.pi * doy / 365.25))


def _features(forecast_in: float, target_date_iso: str) -> list[float]:
    """[1, log(forecast+0.01), sin_season, cos_season]."""
    log_f = math.log(max(0.0, forecast_in) + 0.01)
    ss, cs = _season(target_date_iso)
    return [1.0, log_f, ss, cs]


# ───── logistic regression — plain numpy IRLS ────────────────────────

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def fit_logistic(X: Sequence[Sequence[float]], y: Sequence[int],
                  max_iter: int = 50, tol: float = 1e-6, l2: float = 0.5):
    """
    Logistic regression via IRLS. Returns β or None on failure.

    y in {0, 1}. X has intercept column prepended. l2 penalty (ridge-
    like) on all coefs except the intercept, keeps the fit stable at
    low N and in the presence of degenerate predictors (all-dry or
    all-wet windows).
    """
    import numpy as np
    if not X or not y:
        return None
    X_np = np.asarray(X, dtype=float)
    y_np = np.asarray(y, dtype=float)
    n, k = X_np.shape
    if n < k + 2:
        return None
    beta = np.zeros(k)
    reg = np.eye(k) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        eta = X_np @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
        W = p * (1.0 - p)
        W = np.clip(W, 1e-6, None)
        z = eta + (y_np - p) / W
        try:
            H = X_np.T @ (W[:, None] * X_np) + reg
            g = X_np.T @ (W * z)
            new_beta = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(new_beta - beta)) < tol:
            beta = new_beta
            break
        beta = new_beta
    return [float(b) for b in beta]


def predict_p_wet(beta: Optional[Sequence[float]],
                   forecast_in: float, target_date_iso: str) -> Optional[float]:
    if beta is None:
        return None
    x = _features(forecast_in, target_date_iso)
    eta = sum(b * xi for b, xi in zip(beta, x))
    return _sigmoid(eta)


# ───── log-linear amount regression — plain numpy ridge ──────────────

def fit_log_amount(X: Sequence[Sequence[float]], y_amount: Sequence[float],
                    l2: float = 0.5):
    """
    Fit log(amount + 0.01) = β · features using ridge regression.
    X must only include WET days (amount > 0). Intercept un-penalised.
    """
    import numpy as np
    if not X or not y_amount:
        return None
    X_np = np.asarray(X, dtype=float)
    y_log = np.log(np.asarray(y_amount, dtype=float) + 0.01)
    n, k = X_np.shape
    if n < k + 2:
        return None
    reg = np.eye(k) * l2
    reg[0, 0] = 0.0
    try:
        gram = X_np.T @ X_np + reg
        beta = np.linalg.solve(gram, X_np.T @ y_log)
    except np.linalg.LinAlgError:
        return None
    return [float(b) for b in beta]


def predict_amount_given_wet(beta: Optional[Sequence[float]],
                              forecast_in: float, target_date_iso: str) -> Optional[float]:
    """Return E[amount | wet] in inches."""
    if beta is None:
        return None
    x = _features(forecast_in, target_date_iso)
    log_amount = sum(b * xi for b, xi in zip(beta, x))
    return max(0.0, math.exp(log_amount) - 0.01)


# ───── compound forecast ─────────────────────────────────────────────

def compound_forecast(p_wet: Optional[float],
                       amount_given_wet: Optional[float]) -> Optional[float]:
    """E[amount] = P(wet) · E[amount | wet]."""
    if p_wet is None or amount_given_wet is None:
        return None
    return p_wet * amount_given_wet


# ───── walk-forward driver ───────────────────────────────────────────

def walk_forward_two_stage(station_rows: list[dict],
                            station_obs: dict[str, dict],
                            threshold: float = 0.01,
                            min_train_n: int = 30):
    """
    station_rows: [{logged_date, target_date, lead_days, forecast_in, ...}]
    station_obs:  {target_date: {precip_in: float, ...}}
    Returns per-day result dicts with p_wet, amount_given_wet, compound.
    """
    # Collect (date, forecast_in, observed_in) sorted by target_date
    pairs = []
    for r in station_rows:
        f = r.get("forecast_in")
        tgt = r.get("target_date")
        if f is None or tgt is None:
            continue
        o = (station_obs.get(tgt) or {}).get("precip_in")
        if o is None:
            continue
        pairs.append((tgt, f, o))
    pairs.sort()

    out = []
    for i, (tgt, f, o) in enumerate(pairs):
        # Training = all strictly-earlier pairs
        training = pairs[:i]
        if len(training) < min_train_n:
            continue
        # Stage 1 training set
        X1 = [_features(tf, td) for (td, tf, _) in training]
        y1 = [1 if to > threshold else 0 for (_, _, to) in training]
        # Degenerate case: all wet or all dry — logistic is undefined
        if sum(y1) in (0, len(y1)):
            continue
        beta1 = fit_logistic(X1, y1)
        # Stage 2 training set — wet days only
        wet_pairs = [(td, tf, to) for (td, tf, to) in training if to > threshold]
        if len(wet_pairs) < 8:
            # Not enough wet training rows for a reasonable amount model
            beta2 = None
        else:
            X2 = [_features(tf, td) for (td, tf, _) in wet_pairs]
            y2 = [to for (_, _, to) in wet_pairs]
            beta2 = fit_log_amount(X2, y2)

        p_wet = predict_p_wet(beta1, f, tgt)
        amount_wet = predict_amount_given_wet(beta2, f, tgt) if beta2 else None
        compound = compound_forecast(p_wet, amount_wet)

        out.append({
            "target_date": tgt,
            "raw_forecast_in": f,
            "observed_in": o,
            "p_wet": round(p_wet, 4) if p_wet is not None else None,
            "amount_given_wet": round(amount_wet, 4) if amount_wet is not None else None,
            "compound_forecast_in": round(compound, 4) if compound is not None else None,
            "n_train": len(training),
            "n_train_wet": len(wet_pairs),
        })
    return out

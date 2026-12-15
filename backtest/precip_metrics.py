"""
precip_metrics.py — scoring primitives for precipitation forecasts.

Precipitation is a different forecasting problem from temperature:
error distributions are heavy-tailed and bounded at zero, "the weather
happened or it didn't" is as important as "how much," and timing errors
matter at hourly resolution even when daily accumulation is right.

This module provides:

  Deterministic accumulation
    mae(f, o)            — mean absolute error on amounts
    rmse(f, o)
    bias(f, o)           — mean signed error

  Event detection at a threshold θ
    contingency_table(f, o, theta) → {hits, misses, false_alarms, correct_neg}
    pod(ct)              — probability of detection = hits / (hits + misses)
    far(ct)              — false alarm ratio    = fa  / (hits + fa)
    csi(ct)              — critical success idx = hits / (hits + fa + misses)
    bias_score(ct)       — frequency bias = (hits + fa) / (hits + misses)

  Probabilistic (requires a probability p ∈ [0, 1] and an outcome 0/1)
    brier(p, o)
    reliability_diagram(ps, os, n_bins=10)

  Hourly-timing (needs hourly series per event)
    onset_hour_error(forecast_series, observed_series, threshold)
    event_duration_error(...)

Design decisions:
  - Threshold 0.01" is "measurable precip" — matches NWS convention.
    Secondary thresholds 0.10" and 0.50" expose moderate and heavy
    rain skill.
  - Dry-window length: longest consecutive sequence of hours below a
    threshold within a forecast period.
  - Bootstrap CI for all these lives in the harness; this module is
    pure scoring.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence


# Default amount thresholds (inches). Modify at the call site when
# evaluating on non-US data.
THRESHOLD_TRACE    = 0.01
THRESHOLD_MODERATE = 0.10
THRESHOLD_HEAVY    = 0.50


# ───── deterministic accumulation ─────────────────────────────────────

def mae(forecast: Sequence[float], observed: Sequence[float]) -> float:
    pairs = [(f, o) for f, o in zip(forecast, observed)
             if f is not None and o is not None]
    if not pairs:
        return float("nan")
    return sum(abs(f - o) for f, o in pairs) / len(pairs)


def rmse(forecast: Sequence[float], observed: Sequence[float]) -> float:
    pairs = [(f, o) for f, o in zip(forecast, observed)
             if f is not None and o is not None]
    if not pairs:
        return float("nan")
    return math.sqrt(sum((f - o) ** 2 for f, o in pairs) / len(pairs))


def bias(forecast: Sequence[float], observed: Sequence[float]) -> float:
    pairs = [(f, o) for f, o in zip(forecast, observed)
             if f is not None and o is not None]
    if not pairs:
        return float("nan")
    return sum(f - o for f, o in pairs) / len(pairs)


# ───── event detection ────────────────────────────────────────────────

def contingency_table(forecast: Sequence[float], observed: Sequence[float],
                       threshold: float = THRESHOLD_TRACE) -> dict:
    """
    For a pair of amount sequences, classify each day as hit / miss /
    false alarm / correct negative at the given threshold.

    threshold is a floor — "exceeded if > threshold" (strict), to match
    NWS's "measurable" convention (anything > 0.009" rounds to 0.01").
    """
    hits = misses = fa = cn = 0
    for f, o in zip(forecast, observed):
        if f is None or o is None:
            continue
        f_wet = f > threshold
        o_wet = o > threshold
        if f_wet and o_wet:
            hits += 1
        elif f_wet and not o_wet:
            fa += 1
        elif (not f_wet) and o_wet:
            misses += 1
        else:
            cn += 1
    return {"hits": hits, "misses": misses,
            "false_alarms": fa, "correct_neg": cn,
            "n": hits + misses + fa + cn, "threshold": threshold}


def pod(ct: dict) -> float:
    denom = ct["hits"] + ct["misses"]
    return ct["hits"] / denom if denom else float("nan")


def far(ct: dict) -> float:
    denom = ct["hits"] + ct["false_alarms"]
    return ct["false_alarms"] / denom if denom else float("nan")


def csi(ct: dict) -> float:
    denom = ct["hits"] + ct["false_alarms"] + ct["misses"]
    return ct["hits"] / denom if denom else float("nan")


def bias_score(ct: dict) -> float:
    """Frequency bias: >1 means we over-predict events, <1 under-predict."""
    denom = ct["hits"] + ct["misses"]
    return (ct["hits"] + ct["false_alarms"]) / denom if denom else float("nan")


# ───── probabilistic ──────────────────────────────────────────────────

def brier(ps: Sequence[float], os: Sequence[float]) -> float:
    """Brier score for binary occurrence. ps in [0,1], os in {0,1}."""
    pairs = [(p, o) for p, o in zip(ps, os)
             if p is not None and o is not None]
    if not pairs:
        return float("nan")
    return sum((p - o) ** 2 for p, o in pairs) / len(pairs)


def reliability_diagram(ps: Sequence[float], os: Sequence[float],
                         n_bins: int = 10) -> list[dict]:
    """
    Return one bin per probability decile:
      {bin, p_mean, observed_freq, n}
    Rows sorted by bin. Empty bins are included so a dashboard can
    render the full curve.
    """
    bins = defaultdict(lambda: {"ps": [], "os": []})
    for p, o in zip(ps, os):
        if p is None or o is None:
            continue
        b = min(int(p * n_bins), n_bins - 1)
        bins[b]["ps"].append(p)
        bins[b]["os"].append(o)
    rows = []
    for b in range(n_bins):
        rec = bins.get(b, {"ps": [], "os": []})
        n = len(rec["ps"])
        rows.append({
            "bin":            b,
            "p_lo":           b / n_bins,
            "p_hi":           (b + 1) / n_bins,
            "p_mean":         (sum(rec["ps"]) / n) if n else None,
            "observed_freq":  (sum(rec["os"]) / n) if n else None,
            "n":              n,
        })
    return rows


# ───── hourly timing ──────────────────────────────────────────────────

def onset_hour(series_values: Sequence[float], threshold: float = THRESHOLD_TRACE,
                hour_base: int = 0) -> int | None:
    """
    First hour index whose accumulation is strictly > threshold. Returns
    None if the whole series stays dry. `hour_base` is the hour the
    series starts at (useful when a forecast run begins at fxx 1 rather
    than fxx 0 of the local day).
    """
    for i, v in enumerate(series_values):
        if v is None:
            continue
        if v > threshold:
            return hour_base + i
    return None


def onset_hour_error(forecast_series: Sequence[float],
                     observed_series: Sequence[float],
                     threshold: float = THRESHOLD_TRACE) -> dict:
    """
    Compare forecast and observed hourly precip series. Returns:
      {forecast_onset, observed_onset, error_hours, both_dry, one_dry}

    error_hours: signed hours = forecast - observed. Positive = late.
    both_dry:    neither series exceeded threshold (no event; treat as NaN event).
    one_dry:     one series had an event and the other didn't (asymmetric error).
    """
    fo = onset_hour(forecast_series, threshold)
    oo = onset_hour(observed_series, threshold)
    return {
        "forecast_onset": fo,
        "observed_onset": oo,
        "error_hours":    (fo - oo) if (fo is not None and oo is not None) else None,
        "both_dry":       (fo is None and oo is None),
        "one_dry":        (fo is None) != (oo is None),
    }


def dry_window_longest(series_values: Sequence[float],
                        threshold: float = THRESHOLD_TRACE) -> int:
    """Longest run of consecutive hours with accumulation ≤ threshold."""
    best = cur = 0
    for v in series_values:
        if v is not None and v <= threshold:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


# ───── cumulative-APCP differencing (HRRR-specific) ───────────────────

def diff_cumulative(fxx_to_cumulative: dict[int, float]) -> dict[int, float]:
    """
    HRRR stores APCP as cumulative-since-run. Convert to hourly
    increments by differencing consecutive fxx values.

    Assumes fxx values are sorted at call time; missing hours are
    treated as gaps (incremental set to None for the first hour after
    the gap, since we can't verify whether rain fell during the gap).
    """
    sorted_fxx = sorted(fxx_to_cumulative.keys())
    out: dict[int, float] = {}
    prev_fxx = None
    prev_val = 0.0   # cumulative at fxx=0 is 0 by definition
    for fxx in sorted_fxx:
        v = fxx_to_cumulative[fxx]
        if prev_fxx is not None and fxx - prev_fxx > 1:
            # Gap; cannot attribute accumulation to any specific hour
            out[fxx] = None
        else:
            # max(0, …) because cumulative sometimes dips slightly on
            # model-grid interpolation boundaries
            out[fxx] = max(0.0, v - prev_val)
        prev_fxx, prev_val = fxx, v
    return out

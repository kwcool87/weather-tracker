"""
isotonic.py — pool-adjacent-violators isotonic regression.

Learns a monotone non-decreasing step function f(x) such that f(xᵢ)
best approximates yᵢ in least-squares. Standard probability-
calibration tool: given raw probabilities and binary outcomes, PAV
learns a calibration curve that monotonically maps raw → calibrated.

Zero external dependencies — numpy or scikit-learn would do this in
one line, but we're keeping the forecast engine's dependency surface
light. The implementation is O(n log n) via sort + linear pass.

Usage:
    cal = fit_isotonic(raw_probs, outcomes)
    p_calibrated = predict_isotonic(cal, raw_prob)
"""

from __future__ import annotations

from typing import Sequence


def fit_isotonic(x: Sequence[float], y: Sequence[float]) -> list[tuple[float, float]]:
    """
    Given paired (x, y), fit monotone-non-decreasing y_hat.

    Returns calibration points as [(x_sorted, y_hat_pooled), ...].
    predict_isotonic does step interpolation between these points.
    """
    if not x or not y or len(x) != len(y):
        return []
    # Sort by x
    pairs = sorted(zip(x, y), key=lambda p: p[0])
    # Pool duplicate x upfront — same input must map to one output
    unique_xs: list[float] = []
    unique_ys: list[float] = []
    unique_wts: list[float] = []
    for xi, yi in pairs:
        if unique_xs and xi == unique_xs[-1]:
            unique_ys[-1] = (unique_ys[-1] * unique_wts[-1] + float(yi)) / (
                unique_wts[-1] + 1.0
            )
            unique_wts[-1] += 1.0
        else:
            unique_xs.append(xi)
            unique_ys.append(float(yi))
            unique_wts.append(1.0)

    xs = unique_xs
    ys = unique_ys
    initial_wts = unique_wts
    n = len(xs)

    # PAV: traverse left-to-right, pooling violators until the sequence is
    # non-decreasing.
    pooled_values: list[float] = []
    pooled_weights: list[float] = []
    for v, w0 in zip(ys, initial_wts):
        pooled_values.append(v)
        pooled_weights.append(w0)
        while len(pooled_values) >= 2 and pooled_values[-2] > pooled_values[-1]:
            # Merge last two blocks
            v2 = pooled_values.pop()
            w2 = pooled_weights.pop()
            v1 = pooled_values.pop()
            w1 = pooled_weights.pop()
            merged = (v1 * w1 + v2 * w2) / (w1 + w2)
            pooled_values.append(merged)
            pooled_weights.append(w1 + w2)

    # Reconstitute: each unique x has a weight that represents how many
    # original samples it absorbed. We assign block values back by
    # walking the unique x list and the pooled blocks in parallel,
    # using the ORIGINAL per-unique weights (initial_wts) to decide
    # when a block boundary is reached.
    y_hat = [0.0] * n
    idx = 0
    for v, w in zip(pooled_values, pooled_weights):
        # w is the sum of initial weights for samples now in this block
        acc = 0.0
        while idx < n and acc < w - 1e-9:
            y_hat[idx] = v
            acc += initial_wts[idx]
            idx += 1

    return list(zip(xs, y_hat))


def predict_isotonic(calibration: list[tuple[float, float]], x: float) -> float:
    """
    Step-interpolate (actually: piecewise-constant to the LEFT, clamp
    at endpoints). For a raw probability below the smallest x in the
    calibration set, return the first y_hat; above the largest x,
    return the last y_hat. In between, use the y_hat of the largest
    x_i ≤ x.
    """
    if not calibration:
        return x
    if x <= calibration[0][0]:
        return calibration[0][1]
    if x >= calibration[-1][0]:
        return calibration[-1][1]
    # Linear scan — calibration tables are typically small (~days of
    # training), so this stays fast.
    last_y = calibration[0][1]
    for xi, yi in calibration:
        if xi <= x:
            last_y = yi
        else:
            break
    return last_y

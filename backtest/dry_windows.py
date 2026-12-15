"""
dry_windows.py — forecast dry-weather window verification.

A "dry window" is a maximal run of consecutive hours with per-hour
precipitation < THRESHOLD_TRACE. Scoring:

  1. Detect dry windows in forecast and observed hourly series.
  2. For each FORECAST window (duration >= min_window_h), score it as
     a hit if there exists an OBSERVED window that overlaps by at
     least overlap_frac of the forecast duration.
  3. Report POD / FAR / CSI at window level, plus mean duration error
     for matched windows.

This is what farmers actually care about ("is there a dry stretch
long enough to spray / cut hay / plant?"), orthogonal to rain-event
scoring.
"""

from __future__ import annotations

from backtest.precip_metrics import THRESHOLD_TRACE


def detect_dry_windows(hourly: list[float | None],
                        threshold: float = THRESHOLD_TRACE) -> list[dict]:
    """
    Return [{start_h, end_h, duration_h}] for each maximal run of
    consecutive hours with precip < threshold (strictly). None-valued
    hours are treated as unknown — they BREAK a run (safer than
    assuming dry).
    """
    windows = []
    i = 0
    n = len(hourly)
    while i < n:
        if hourly[i] is None or hourly[i] >= threshold:
            i += 1
            continue
        start = i
        while i < n and hourly[i] is not None and hourly[i] < threshold:
            i += 1
        end = i  # exclusive
        windows.append({"start_h": start, "end_h": end - 1,
                         "duration_h": end - start})
    return windows


def _overlap_hours(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Inclusive endpoints. Return # hours of overlap, or 0 if disjoint."""
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    return max(0, hi - lo + 1)


def match_dry_windows(forecast: list[dict], observed: list[dict],
                       min_window_h: int = 4,
                       overlap_frac: float = 0.5) -> dict:
    """
    Greedy match: for each forecast window of duration >= min_window_h,
    pick the observed window with the largest overlap that also has
    duration >= min_window_h. Hit if overlap / forecast_duration >=
    overlap_frac.

    Returns {hits, false_alarms, misses, matched: [...detail...]}.
    False alarm: forecast window with no overlapping observed window
      of sufficient overlap.
    Miss:        observed window not covered by any forecast window.
    """
    f_wins = [w for w in forecast if w["duration_h"] >= min_window_h]
    o_wins = [w for w in observed if w["duration_h"] >= min_window_h]

    hits = 0
    false_alarms = 0
    matched = []
    used_o = set()
    for fw in f_wins:
        best = None
        best_overlap = 0
        for i, ow in enumerate(o_wins):
            if i in used_o:
                continue
            ov = _overlap_hours(fw["start_h"], fw["end_h"],
                                 ow["start_h"], ow["end_h"])
            if ov > best_overlap:
                best_overlap = ov
                best = i
        if best is not None and best_overlap / fw["duration_h"] >= overlap_frac:
            hits += 1
            used_o.add(best)
            matched.append({
                "forecast": fw,
                "observed": o_wins[best],
                "overlap_h": best_overlap,
                "duration_error_h": fw["duration_h"] - o_wins[best]["duration_h"],
            })
        else:
            false_alarms += 1

    misses = len(o_wins) - hits
    return {
        "hits": hits,
        "false_alarms": false_alarms,
        "misses": misses,
        "matched": matched,
    }


def pod(hits: int, misses: int) -> float:
    return hits / (hits + misses) if (hits + misses) > 0 else 0.0


def far(hits: int, false_alarms: int) -> float:
    total = hits + false_alarms
    return false_alarms / total if total > 0 else 0.0


def csi(hits: int, misses: int, false_alarms: int) -> float:
    denom = hits + misses + false_alarms
    return hits / denom if denom > 0 else 0.0

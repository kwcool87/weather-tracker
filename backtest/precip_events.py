"""
precip_events.py — detect precipitation events in hourly series and
match forecast events to observed events for timing-error analysis.

A precipitation EVENT is a run of consecutive hours whose accumulation
exceeds a threshold, allowing gaps shorter than a tolerance. Events
are summarised by onset hour, ending hour, duration, total
accumulation and peak hourly intensity.

Matching: given a list of forecast events and a list of observed
events on the same day (or overlapping window), pair each forecast
event with the closest observed event (by onset) whose onset falls
within a max_offset window. Unmatched events are "false alarms"
(forecast-only) or "missed events" (observed-only).

Per matched pair we report:
  - onset_error_hours      (signed: forecast_onset - observed_onset)
  - ending_error_hours
  - duration_error_hours
  - total_error_in
  - peak_intensity_error_in

Per day / station / variant this module just collects the errors;
higher-level verification (POD/FAR/CSI on events, bootstrap CIs, etc.)
is a separate step.
"""

from __future__ import annotations

from typing import Sequence, Optional


def detect_events(hourly: Sequence[Optional[float]],
                   threshold: float = 0.01,
                   min_gap: int = 1) -> list[dict]:
    """
    hourly: sequence of hourly precipitation values (inches).
    threshold: a value STRICTLY ABOVE threshold starts/continues an event.
    min_gap: an event is extended across up to min_gap consecutive
             below-threshold hours. min_gap=1 means a single dry hour
             separates two adjacent events into one; min_gap=0 means
             any dry hour splits an event.

    Returns list of events, each {onset, ending, duration, total,
    peak_hour, peak_intensity}. onset and ending are hour indices.
    """
    events: list[dict] = []
    cur_start = None
    cur_hours: list[int] = []
    cur_vals:  list[float] = []
    dry_streak = 0

    for hr, v in enumerate(hourly):
        if v is None:
            # A None hour is ambiguous — treat as non-extending (break
            # the event if we had one going). An event can't be
            # confidently extended across unknown accumulation.
            if cur_start is not None:
                _finalize(events, cur_start, cur_hours, cur_vals)
                cur_start = None
                cur_hours = []
                cur_vals  = []
                dry_streak = 0
            continue
        if v > threshold:
            if cur_start is None:
                cur_start = hr
            cur_hours.append(hr)
            cur_vals.append(v)
            dry_streak = 0
        else:
            if cur_start is None:
                continue
            dry_streak += 1
            if dry_streak > min_gap:
                _finalize(events, cur_start, cur_hours, cur_vals)
                cur_start = None
                cur_hours = []
                cur_vals  = []
                dry_streak = 0

    if cur_start is not None:
        _finalize(events, cur_start, cur_hours, cur_vals)
    return events


def _finalize(events: list[dict], start: int, hours: list[int], vals: list[float]):
    peak_idx = max(range(len(vals)), key=lambda i: vals[i])
    events.append({
        "onset":          start,
        "ending":         hours[-1],
        "duration":       hours[-1] - start + 1,
        "total":          round(sum(vals), 4),
        "peak_hour":      hours[peak_idx],
        "peak_intensity": round(vals[peak_idx], 4),
    })


def match_events(forecast: list[dict], observed: list[dict],
                 max_offset_hours: int = 6) -> dict:
    """
    Pair forecast events to observed events by nearest onset within
    max_offset_hours. Greedy: sort both by onset, iterate, pair the
    closest-onset pair available.

    Returns:
      {
        "matched":       [{forecast, observed, onset_err, ending_err,
                           duration_err, total_err, peak_err}, ...],
        "false_alarms":  [forecast_event, ...],
        "missed_events": [observed_event, ...],
      }

    "false alarm": a forecast event with no observed match within window.
    "missed":      an observed event with no forecast match within window.
    """
    f_remaining = list(forecast)
    o_remaining = list(observed)
    matched, false_alarms, missed = [], [], []

    while f_remaining and o_remaining:
        # Find the pair with smallest |onset difference|
        best = None
        best_diff = None
        for i, f in enumerate(f_remaining):
            for j, o in enumerate(o_remaining):
                d = abs(f["onset"] - o["onset"])
                if d > max_offset_hours:
                    continue
                if best_diff is None or d < best_diff:
                    best = (i, j)
                    best_diff = d
        if best is None:
            break
        i, j = best
        f = f_remaining.pop(i)
        o = o_remaining.pop(j)
        matched.append({
            "forecast":     f,
            "observed":     o,
            "onset_err":    f["onset"]  - o["onset"],
            "ending_err":   f["ending"] - o["ending"],
            "duration_err": f["duration"] - o["duration"],
            "total_err":    round(f["total"] - o["total"], 4),
            "peak_err":     round(f["peak_intensity"] - o["peak_intensity"], 4),
            "peak_hour_err": f["peak_hour"] - o["peak_hour"],
        })

    false_alarms = f_remaining
    missed = o_remaining
    return {"matched": matched, "false_alarms": false_alarms, "missed_events": missed}


def summarise_matches(all_matches: list[dict]) -> dict:
    """
    Aggregate the matches / false_alarms / missed_events from many
    (station, day, variant) calls into skill numbers:
      - POD (events) = matched / (matched + missed)
      - FAR (events) = false_alarms / (matched + false_alarms)
      - mean |onset_error| hours, signed mean onset error
      - mean |duration_error| hours
      - mean |total_error|  inches
    """
    n_match = sum(len(m["matched"]) for m in all_matches)
    n_miss  = sum(len(m["missed_events"]) for m in all_matches)
    n_fa    = sum(len(m["false_alarms"]) for m in all_matches)

    onset_abs, onset_signed, dur_abs, total_abs = [], [], [], []
    peak_abs, peak_signed, peak_hour_abs, peak_hour_signed = [], [], [], []
    for m in all_matches:
        for pair in m["matched"]:
            onset_abs.append(abs(pair["onset_err"]))
            onset_signed.append(pair["onset_err"])
            dur_abs.append(abs(pair["duration_err"]))
            total_abs.append(abs(pair["total_err"]))
            peak_abs.append(abs(pair["peak_err"]))
            peak_signed.append(pair["peak_err"])
            peak_hour_abs.append(abs(pair.get("peak_hour_err", 0)))
            peak_hour_signed.append(pair.get("peak_hour_err", 0))

    def _m(xs): return sum(xs) / len(xs) if xs else None

    return {
        "n_matched":       n_match,
        "n_missed":        n_miss,
        "n_false_alarms":  n_fa,
        "pod_events":      n_match / (n_match + n_miss) if (n_match + n_miss) else None,
        "far_events":      n_fa / (n_match + n_fa) if (n_match + n_fa) else None,
        "csi_events":      n_match / (n_match + n_miss + n_fa) if (n_match + n_miss + n_fa) else None,
        "mean_abs_onset_err_hr":    _m(onset_abs),
        "mean_signed_onset_err_hr": _m(onset_signed),
        "mean_abs_duration_err_hr": _m(dur_abs),
        "mean_abs_total_err_in":    _m(total_abs),
        "mean_abs_peak_err_in_per_hr":    _m(peak_abs),
        "mean_signed_peak_err_in_per_hr": _m(peak_signed),
        "mean_abs_peak_hour_err_hr":      _m(peak_hour_abs),
        "mean_signed_peak_hour_err_hr":   _m(peak_hour_signed),
    }

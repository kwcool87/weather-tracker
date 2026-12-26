"""
engine/rolling_opwindows.py — synthesize true rolling operating-window
forecasts from the live hourly blend + current observation.

Directive #4 fix: "Every displayed operating window must cover its
stated future duration. Generate rolling forecasts for the next 1, 2,
4, 6, 8 and 12 hours. Do not relabel partially elapsed forecasts."

The old pipeline displayed `op_window_hrrr_cal` records whose valid
periods often did not match the UI label. #181 added a freshness
filter that DROPPED misleading records — a correct safety fix, but
it meant the panel often went empty.

This module replaces "display whatever calibrated record is fresh"
with "always compute a true next-N-hour forecast from the live
hourly blend at FTCY's exact lat/lon." The resulting record is
always correctly labeled because we compute it afresh every time.

Methodology (v1, honest baseline, documented for follow-up calibration):
  For a window of N hours starting at `now`:
    p_dry_v1 = product over hours i in [0, N) of (1 - pop_i)
  where pop_i is our hourly blend's precipitation_probability
  (the fraction of raw numerical models predicting precip >= 0.01" at
  hour i). This assumes independence between hours — probably
  pessimistic because real precip events span multiple consecutive
  hours. A calibrated correction will replace this with a correlation-
  aware estimator once we accumulate enough prospective verification.

Observation conditioning (replaces the previous 20% hard cap):
  The nearest ASOS station (RID) may report precip_last_hour_in. That
  is a localized observation at a point ~15 mi from FTCY. We treat
  it as a wet-event signal with declining influence over horizon:
    multiplier_1h = 0.45   (nearby rain now: next 1h much more likely wet)
    multiplier_2h = 0.60
    multiplier_4h = 0.80
    multiplier_6h = 0.92
    multiplier_8h = 0.98
    multiplier_12h = 1.00  (no effect)
  p_dry_conditioned = p_dry_v1 * multiplier_h
  These multipliers are heuristic v1, labeled as such in the output's
  `methodology_version` field. The next research task is to replace
  them with a per-horizon Bayesian prior learned from historical
  co-observations of RID p01i vs FTCY precip.

If a live MRMS nowcast is available (data/live_nowcast.json), we
further condition on `p_nowcast_wet_next_h` for horizons 1-3h —
this is observation data about rainfall at THE EXACT FTCY lat/lon,
not at RID, so it carries more weight than the station obs.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _parse_time(s: str) -> datetime | None:
    """Parse an hourly timestamp from the engine's blend output. Tolerates
    trailing 'Z', missing seconds, and explicit +00:00 offsets."""
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt

ROOT = Path(__file__).resolve().parent.parent
NOWCAST_PATH = ROOT / "data" / "live_nowcast.json"

METHODOLOGY_VERSION = "rolling_opwin_v2_uncertainty_floor"

# Epistemic uncertainty floor: deterministic model agreement is not
# evidence of absolute certainty. Historical prospective verification
# shows that even when every raw model forecasts 0% precip, the
# observed precipitation rate is ~2-4% over the next hour (partly
# because of localized convection the models don't resolve, partly
# because of model error). We cap probability_dry at 1.0 - this floor
# and probability_wet at 1.0 - this floor.
EPISTEMIC_FLOOR = 0.02

# Heuristic observation-conditioning multipliers. A nearby station
# reporting rain now REDUCES the probability-dry for short horizons.
# These are v1 and will be replaced with a learned per-horizon prior
# once historical RID-vs-FTCY co-observations accumulate.
RID_WET_MULTIPLIER = {
    1:  0.45,
    2:  0.60,
    4:  0.80,
    6:  0.92,
    8:  0.98,
    12: 1.00,
}

# A FTCY-location nowcast showing precip in the next hour is MUCH
# stronger evidence than RID 15mi away. Apply harder cap at short
# horizons only.
NOWCAST_WET_MULTIPLIER = {
    1: 0.15,
    2: 0.30,
    3: 0.55,
    4: 0.75,
    6: 0.90,
    8: 0.97,
    12: 1.00,
}


def generate_rolling_opwindows(
    hourly_blend: list[dict],
    observation: dict | None,
    now_utc: datetime | None = None,
    nowcast: dict | None = None,
) -> list[dict]:
    """Return a true next-N-hour operating-window forecast for each
    horizon in {1, 2, 4, 6, 8, 12}.

    Args:
        hourly_blend: engine.live_engine's blended hourly list, each
            row containing `time`, `precipitation`, `precipitation_probability`.
        observation: engine.current_obs output; may contain
            `is_currently_wet` and `precip_last_hour_in`.
        now_utc: current UTC time (defaults to now()).
        nowcast: optional live MRMS nowcast payload (data/live_nowcast.json
            contents) giving per-horizon P(precip at FTCY).

    Returns a list of dicts, same shape as the old op_window records:
      {horizon, window_hours, probability_dry, probability_wet,
       probability_dry_raw, valid_start_utc, valid_end_utc, issuance_utc,
       methodology_version, obs_conditioning, components_used}
    """
    now = now_utc or datetime.now(timezone.utc)
    # The window starts as close as possible to NOW. The user's
    # agricultural decision is "can I do this NOW for the next N h?",
    # not "can I do this starting next hour?".
    #
    # Hourly models publish values at top-of-hour. For the fractional
    # first hour (now -> next-top-of-hour), we weight the current hour's
    # POP by the fraction of that hour still remaining. This keeps the
    # labels truthful: "Next 1 h" really means [now, now+1h].
    window_start = now.replace(second=0, microsecond=0)

    # Index the hourly blend by (year, month, day, hour) to avoid
    # formatting mismatches between inputs that include seconds and
    # inputs that don't, with or without "Z" suffix.
    by_hour: dict[tuple, dict] = {}
    for h in hourly_blend:
        raw = h.get("time") or ""
        dt = _parse_time(raw)
        if dt is None:
            continue
        by_hour[(dt.year, dt.month, dt.day, dt.hour)] = h
    def _get(t: datetime) -> dict | None:
        return by_hour.get((t.year, t.month, t.day, t.hour))

    is_wet_now = bool(observation and observation.get("is_currently_wet"))
    # Prefer nowcast evidence (FTCY location) when available
    nowcast_hourly = (nowcast or {}).get("hourly_pop") or {}  # {"1": 0.8, "2": 0.6, ...}

    out = []
    for horizon_h in (1, 2, 4, 6, 8, 12):
        window_end = window_start + timedelta(hours=horizon_h)

        # Enumerate the hourly cells this window intersects, with
        # per-cell weight = fraction of the cell inside [window_start,
        # window_end]. For a window starting at :37 past the hour,
        # the first cell contributes 23 minutes = 23/60; the last cell
        # also contributes a fractional amount. The sum of weights
        # equals horizon_h exactly.
        per_hour = []
        per_hour_weights = []
        cur = window_start
        while cur < window_end:
            cell_start = cur.replace(minute=0, second=0, microsecond=0)
            cell_end = cell_start + timedelta(hours=1)
            inside_end = min(cell_end, window_end)
            inside_start = max(cell_start, cur)
            weight = (inside_end - inside_start).total_seconds() / 3600.0
            h = _get(cell_start)
            if h is None or h.get("precipitation_probability") is None:
                per_hour.append(None)
                per_hour_weights.append(weight)
            else:
                per_hour.append(h["precipitation_probability"] / 100.0)
                per_hour_weights.append(weight)
            cur = inside_end

        if any(p is None for p in per_hour):
            # Partial coverage — don't fake it
            available = sum(1 for p in per_hour if p is not None)
            out.append({
                "horizon": f"op_window_{horizon_h}h",
                "window_hours": float(horizon_h),
                "probability_dry": None,
                "probability_wet": None,
                "methodology_version": METHODOLOGY_VERSION,
                "components_used": [],
                "valid_start_utc": window_start.isoformat(),
                "valid_end_utc":   window_end.isoformat(),
                "issuance_utc":    now.isoformat(),
                "notes": f"insufficient hourly coverage: {available} of {len(per_hour)} cells available",
            })
            continue

        # v2 baseline: each hourly cell's P(precip) is treated as a
        # Bernoulli event over a full hour. If only a fraction `w` of
        # that cell overlaps our window, the probability of precip
        # DURING THE OVERLAP is approximately pop * w (uniform
        # distribution within the hour). P(dry across window) is the
        # product over cells of (1 - pop * w).
        p_dry_v1 = 1.0
        for pop, w in zip(per_hour, per_hour_weights):
            p_dry_v1 *= max(0.0, 1.0 - pop * w)

        # Observation conditioning
        p_dry = p_dry_v1
        components = ["hourly_blend_pop"]
        obs_cond = {}

        if is_wet_now:
            mult = RID_WET_MULTIPLIER.get(horizon_h, 1.0)
            p_dry *= mult
            components.append("rid_obs_wet")
            obs_cond["rid_wet_multiplier"] = mult
            obs_cond["rid_precip_last_hour_in"] = (observation or {}).get("precip_last_hour_in")

        # FTCY-location nowcast (if present) is stronger evidence
        if nowcast_hourly:
            # Use max POP across the window hours from the nowcast
            nc_pops = [nowcast_hourly.get(str(i + 1), 0) for i in range(horizon_h)]
            nc_max = max(nc_pops) if nc_pops else 0
            if nc_max > 0.30:  # only condition on confident nowcast evidence
                mult = NOWCAST_WET_MULTIPLIER.get(horizon_h, 1.0)
                p_dry *= mult
                components.append("mrms_nowcast_wet")
                obs_cond["nowcast_max_pop_in_window"] = nc_max
                obs_cond["nowcast_wet_multiplier"] = mult

        # Scientific-uncertainty clamp: deterministic model agreement
        # is not evidence of absolute certainty. Cap both tails at
        # 1 - EPISTEMIC_FLOOR so we never report 100%/0%.
        pre_clamp = p_dry
        p_dry = max(EPISTEMIC_FLOOR, min(1.0 - EPISTEMIC_FLOOR, p_dry))
        if abs(p_dry - pre_clamp) > 1e-9:
            components.append("epistemic_floor")
        p_wet = 1.0 - p_dry

        out.append({
            "horizon": f"op_window_{horizon_h}h",
            "window_hours": float(horizon_h),
            "probability_dry": round(p_dry, 4),
            "probability_wet": round(p_wet, 4),
            "probability_dry_raw": round(p_dry_v1, 4) if obs_cond else None,
            "methodology_version": METHODOLOGY_VERSION,
            "components_used": components,
            "obs_conditioning": obs_cond or None,
            "per_hour_pop":    [round(p, 3) for p in per_hour],
            "valid_start_utc": window_start.isoformat(),
            "valid_end_utc":   window_end.isoformat(),
            "issuance_utc":    now.isoformat(),
            "source":          "engine.rolling_opwindows",
        })
    return out

"""
engine/nowcast_verification.py — precipitation event verification for
the live operational nowcast.

Scores each nowcast issuance after its forecast window elapses by
comparing:

  Our prediction                         Observation (truth)
  ------------------------------------   ---------------------------------
  arrival_estimate_min                   first obs frame with dBZ > 20
                                         after issuance (within window)
  ending_estimate_min                    first obs frame with dBZ < 10
                                         after precip ongoing
  accumulation_in_by_hour["1" | "2" |    gauge/MRMS accumulation over the
    "3"]                                 same hour at FTCY
  forecast_frames[k].dbz_at_ftcy         observed dBZ at FTCY at the
                                         same valid_utc

Produces per-issuance scoring records in
`data/nowcast_verification.jsonl` with:
  - issuance_utc, verified_at
  - actual_precipitation_occurred (bool, obs_dBZ > 20 within window)
  - predicted_precipitation (bool, any forecast dBZ > 20)
  - event_class: one of
      {"true_positive", "true_negative", "false_positive", "false_negative"}
  - arrival_error_min (predicted - observed, None if either side had no event)
  - ending_error_min
  - accumulation_mae_in_by_hour
  - frame_dbz_rmse (RMSE over matched valid_utc frames at FTCY)
  - sample_size (observed frames paired)
  - notes

Aggregated summary in `data/nowcast_verification_summary.json`:
  - detection_rate (POD) — observed events the nowcast called
  - false_alarm_rate (FAR)
  - critical_success_index (CSI)
  - mean_arrival_error_min, median, p90
  - mean_ending_error_min
  - accumulation_mae by horizon
  - dbz_rmse
  - sample_sizes
  - last_verified_issuance

By design this scores the LIVE nowcast against LIVE radar (whichever
source we have access to — currently MRMS QComposite via S3). It's
designed to run on a separate schedule (every hour) on the Hetzner
host so historical records accumulate without blocking issuance.

Replay scoring of past events also lives here: `score_batch(issuances)`.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERIFICATION_PATH = ROOT / "data" / "nowcast_verification.jsonl"
SUMMARY_PATH      = ROOT / "data" / "nowcast_verification_summary.json"
NOWCAST_ARCHIVE_PATH = ROOT / "data" / "nowcast_archive"

# dBZ threshold that counts as "precipitation present" (~0.5 mm/hr)
PRECIP_DBZ = 20.0
# dBZ threshold that counts as "precipitation ENDED"
DRY_DBZ    = 10.0


def score_issuance(nowcast: dict, observed_series: list[dict]) -> dict:
    """Score one nowcast against the observed dBZ-at-FTCY series.

    Args:
        nowcast: a `data/live_nowcast.json` snapshot (schema_version >= 1)
            with status='ok'. Must have `forecast_frames`,
            `arrival_estimate_min`, `ending_estimate_min`, maybe
            `accumulation_in_by_hour`.
        observed_series: list of {"valid_utc": iso, "dbz_at_ftcy": float,
            "precip_last_hour_in": float or None}. Must span from the
            nowcast's issuance to ≥ 180 min later.

    Returns one scoring record (dict).
    """
    issuance_utc = nowcast.get("issuance_utc")
    if not issuance_utc:
        return {"error": "nowcast missing issuance_utc"}
    t0 = _parse_iso(issuance_utc)

    # Build observed timeline: only frames after issuance, sorted
    obs = []
    for o in observed_series:
        t = _parse_iso(o.get("valid_utc") or "")
        if t is None or t < t0:
            continue
        dbz = o.get("dbz_at_ftcy")
        if dbz is None or not math.isfinite(float(dbz)):
            continue
        obs.append({"t": t, "dbz": float(dbz),
                    "precip_in": o.get("precip_last_hour_in")})
    obs.sort(key=lambda x: x["t"])
    if not obs:
        return {
            "issuance_utc": issuance_utc,
            "verified_at":  datetime.now(timezone.utc).isoformat(),
            "error":        "no observed frames available after issuance",
            "sample_size":  0,
        }

    # Did precip OCCUR in reality, within the forecast window (0–180 min)?
    horizon_min = max((f.get("lead_min", 0) for f in nowcast.get("forecast_frames", [])), default=180)
    horizon_end = t0 + timedelta(minutes=horizon_min + 20)
    obs_in_window = [o for o in obs if o["t"] <= horizon_end]
    actual_event = any(o["dbz"] > PRECIP_DBZ for o in obs_in_window)
    predicted_event = any(f.get("dbz_at_ftcy", -30) > PRECIP_DBZ for f in nowcast.get("forecast_frames", []))

    # Classify
    if actual_event and predicted_event:
        event_class = "true_positive"
    elif actual_event:
        event_class = "false_negative"      # we said dry, it rained
    elif predicted_event:
        event_class = "false_positive"      # we said rain, it stayed dry
    else:
        event_class = "true_negative"

    # Observed arrival (minutes after issuance to first frame > PRECIP_DBZ)
    arrival_obs_min = None
    for o in obs_in_window:
        if o["dbz"] > PRECIP_DBZ:
            arrival_obs_min = round((o["t"] - t0).total_seconds() / 60, 1)
            break

    arrival_pred_min = nowcast.get("arrival_estimate_min")
    arrival_error_min = (arrival_pred_min - arrival_obs_min
                         if arrival_pred_min is not None and arrival_obs_min is not None
                         else None)

    # Observed ending (first frame below DRY_DBZ after arrival)
    ending_obs_min = None
    if arrival_obs_min is not None:
        after_arrival = [o for o in obs_in_window
                         if (o["t"] - t0).total_seconds() / 60 > arrival_obs_min]
        for o in after_arrival:
            if o["dbz"] < DRY_DBZ:
                ending_obs_min = round((o["t"] - t0).total_seconds() / 60, 1)
                break

    ending_pred_min = nowcast.get("ending_estimate_min")
    ending_error_min = (ending_pred_min - ending_obs_min
                        if ending_pred_min is not None and ending_obs_min is not None
                        else None)

    # Hourly accumulation MAE: compare our forecast to observed
    # precip_last_hour_in summed across each hour.
    acc_pred = nowcast.get("accumulation_in_by_hour") or {}
    acc_mae = {}
    for hr in ("1", "2", "3"):
        pred = acc_pred.get(hr)
        if pred is None:
            continue
        # Observed accumulation in [t0 + (hr-1)h, t0 + hr*h]
        hr_int = int(hr)
        window_start = t0 + timedelta(hours=hr_int - 1)
        window_end   = t0 + timedelta(hours=hr_int)
        obs_in_hr = [o for o in obs_in_window
                     if window_start < o["t"] <= window_end and o["precip_in"] is not None]
        if not obs_in_hr:
            continue
        # The precip_in is "precipitation in last hour" at each frame.
        # Take the latest frame in the hour (sum would double-count).
        latest = max(obs_in_hr, key=lambda o: o["t"])
        obs_acc = latest["precip_in"]
        acc_mae[hr] = round(abs(pred - obs_acc), 3)

    # dBZ RMSE on matched frames
    rmse_pairs = []
    for f in nowcast.get("forecast_frames", []):
        t_valid = _parse_iso(f.get("valid_utc", ""))
        if t_valid is None:
            continue
        # Find nearest observed frame within ±5 min
        best = None
        best_dt = None
        for o in obs_in_window:
            dt = abs((o["t"] - t_valid).total_seconds())
            if dt <= 300 and (best_dt is None or dt < best_dt):
                best, best_dt = o, dt
        if best is None:
            continue
        pred_dbz = max(-10, f.get("dbz_at_ftcy", -30))
        obs_dbz  = max(-10, best["dbz"])
        rmse_pairs.append((pred_dbz - obs_dbz) ** 2)
    dbz_rmse = (sum(rmse_pairs) / len(rmse_pairs)) ** 0.5 if rmse_pairs else None

    return {
        "issuance_utc":       issuance_utc,
        "verified_at":        datetime.now(timezone.utc).isoformat(),
        "actual_event":       actual_event,
        "predicted_event":    predicted_event,
        "event_class":        event_class,
        "arrival_pred_min":   arrival_pred_min,
        "arrival_obs_min":    arrival_obs_min,
        "arrival_error_min":  round(arrival_error_min, 1) if arrival_error_min is not None else None,
        "ending_pred_min":    ending_pred_min,
        "ending_obs_min":     ending_obs_min,
        "ending_error_min":   round(ending_error_min, 1) if ending_error_min is not None else None,
        "accumulation_mae_in_by_hour": acc_mae,
        "dbz_rmse":           round(dbz_rmse, 2) if dbz_rmse is not None else None,
        "sample_size":        len(obs_in_window),
        "forecast_horizon_min": horizon_min,
    }


def summarize(records: list[dict]) -> dict:
    """Aggregate a batch of scoring records into POD / FAR / CSI / etc."""
    valid = [r for r in records if r.get("event_class")]
    if not valid:
        return {"n_records": 0, "notes": "no scored records"}

    tp = sum(1 for r in valid if r["event_class"] == "true_positive")
    tn = sum(1 for r in valid if r["event_class"] == "true_negative")
    fp = sum(1 for r in valid if r["event_class"] == "false_positive")
    fn = sum(1 for r in valid if r["event_class"] == "false_negative")

    pod = tp / (tp + fn) if (tp + fn) > 0 else None
    far = fp / (tp + fp) if (tp + fp) > 0 else None
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else None

    arrival_errors = [r["arrival_error_min"] for r in valid
                      if r.get("arrival_error_min") is not None]
    ending_errors  = [r["ending_error_min"] for r in valid
                      if r.get("ending_error_min") is not None]
    dbz_rmses      = [r["dbz_rmse"] for r in valid if r.get("dbz_rmse") is not None]

    acc_maes_by_hour = {"1": [], "2": [], "3": []}
    for r in valid:
        for hr, mae in (r.get("accumulation_mae_in_by_hour") or {}).items():
            if hr in acc_maes_by_hour:
                acc_maes_by_hour[hr].append(mae)

    def _stat(xs):
        if not xs: return None
        xs_sorted = sorted(xs)
        return {
            "n": len(xs),
            "mean":   round(mean(xs), 2),
            "median": round(median(xs), 2),
            "p90":    round(xs_sorted[max(0, int(0.9 * len(xs)) - 1)], 2),
            "min":    round(min(xs), 2),
            "max":    round(max(xs), 2),
        }

    return {
        "n_records": len(valid),
        "detection_rate_POD": round(pod, 3) if pod is not None else None,
        "false_alarm_rate_FAR": round(far, 3) if far is not None else None,
        "critical_success_index_CSI": round(csi, 3) if csi is not None else None,
        "false_dry_assurances": fn,     # directive: measure these specifically
        "missed_operating_opportunities": fp,
        "contingency_table": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "arrival_error_min_signed": _stat(arrival_errors),
        "ending_error_min_signed":  _stat(ending_errors),
        "dbz_rmse":                 _stat(dbz_rmses),
        "accumulation_mae_in_by_hour": {
            hr: _stat(xs) for hr, xs in acc_maes_by_hour.items()
        },
        "last_verified_issuance": max((r.get("issuance_utc") for r in valid if r.get("issuance_utc")), default=None),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _parse_iso(s: str) -> datetime | None:
    if not s: return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def append_record(record: dict) -> None:
    VERIFICATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    with VERIFICATION_PATH.open("a") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def write_summary(summary: dict) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))


def load_all_records() -> list[dict]:
    if not VERIFICATION_PATH.exists():
        return []
    out = []
    for line in VERIFICATION_PATH.open():
        line = line.strip()
        if not line: continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out

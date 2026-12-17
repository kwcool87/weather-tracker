"""Precipitation timing framework-port (directive #2).

Framework-verified onset / ending / duration timing errors for HRRR
precipitation forecasts against IEM ASOS hourly gauges.

Legacy drivers (timing_correction_iem.py, timing_bias_correction.py,
timing_vs_atmo_regime.py) computed similar metrics without the shared
scientific_verification framework. This module ports timing
verification to MatchedSample + require_integrity_ok +
calendar_day_block_bootstrap so the previously-reported claims are
re-evaluated under proper paired bootstrap.

Event definition:
  A **precipitation event** on day D at station S is a maximal run of
  consecutive hours with hourly precipitation ≥ 0.01 (trace threshold).
  An event's attributes:
    onset_hour_of_day   : first wet hour (UTC)
    ending_hour_of_day  : last wet hour + 1 (UTC)
    duration_h          : ending - onset

Matching:
  A forecast event F matches an observed event O iff their time
  intervals overlap by at least OVERLAP_FRAC of F's duration.
  Unmatched F → **false alarm**. Unmatched O → **missed event**.

Metrics (over matched events):
  onset_err_h      = fcst_onset - obs_onset (signed)
  ending_err_h     = fcst_ending - obs_ending (signed)
  duration_err_h   = fcst_duration - obs_duration (signed)
  mean / median / MAE of each

Population metrics (over all samples):
  missed_rate    = n_missed / n_observed_events
  false_alarm    = n_false_alarms / n_forecast_events
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.data_partitions import partition_of_month
from backtest.precip_metrics import diff_cumulative, THRESHOLD_TRACE
from backtest.scientific_verification import (
    MatchedSample,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    source_availability_utc,
)

MM_TO_IN = 0.0393700787
# Multiple matching tolerances reported side-by-side. Primary = "any
# overlap counts" (overlap >= 1 hour) since many events are 1-hour
# duration where fractional overlap is pathological.
MATCHING_TOLERANCES = (
    ("strict_half",  0.50),
    ("strict_third", 0.33),
    ("lenient_any",  0.00),  # any 1+ hour overlap
)
PRIMARY_TOLERANCE_NAME = "lenient_any"
ET = ZoneInfo("America/Indiana/Indianapolis")

ROOT = Path(__file__).resolve().parent.parent
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
SUMMARY_PATH = ROOT / "backtest" / "timing_framework_summary.json"


# -----------------------------------------------------------------------------
# Obs loading
# -----------------------------------------------------------------------------

def _load_iem_hourly_by_date(station: str) -> Dict[str, List[Optional[float]]]:
    """Return {local_date_UTC_day (yyyy-mm-dd of init): hourly precip [24]}."""
    path = IEM_HOURLY_DIR / f"{station}.jsonl"
    if not path.exists():
        return {}
    by_date: Dict[str, List[Optional[float]]] = defaultdict(lambda: [None] * 24)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v_iso = r.get("valid_utc")
        p = r.get("precip_in")
        if v_iso is None or p is None:
            continue
        try:
            t = datetime.fromisoformat(v_iso)
        except ValueError:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        local = t.astimezone(ET)
        date_key = local.strftime("%Y-%m-%d")
        if 0 <= local.hour < 24:
            by_date[date_key][local.hour] = float(p)
    return dict(by_date)


def _hrrr_hourly_by_station_date(records: List[dict]
                                   ) -> Dict[Tuple[str, str], Tuple[List[Optional[float]], datetime]]:
    per_init_apcp: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        init_iso = r.get("init_datetime")
        fxx = r.get("fxx")
        val = r.get("value")
        station = r.get("station_id")
        if None in (init_iso, fxx, val, station):
            continue
        per_init_apcp[(station, init_iso)][int(fxx)] = float(val)

    out: Dict[Tuple[str, str], Tuple[List[Optional[float]], datetime]] = {}
    for (station, init_iso), fxx_vals in per_init_apcp.items():
        init_utc = datetime.fromisoformat(init_iso)
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        init_local = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        hourly_mm = diff_cumulative(fxx_vals)
        buf: List[Optional[float]] = [None] * 24
        for fxx, mm in hourly_mm.items():
            if mm is None:
                continue
            hour_idx = (init_utc.hour + fxx - 1) % 24
            if 0 <= hour_idx < 24:
                buf[hour_idx] = max(0.0, mm) * MM_TO_IN
        out[(station, init_local)] = (buf, init_utc)
    return out


# -----------------------------------------------------------------------------
# Event detection / matching
# -----------------------------------------------------------------------------

def detect_events(hourly: List[Optional[float]],
                    threshold: float = THRESHOLD_TRACE) -> List[dict]:
    """Return sorted list of {onset, ending, duration_h} for maximal
    runs of consecutive hours with precip >= threshold.

    None-hours break a run (missing-data conservative).
    """
    events: List[dict] = []
    i = 0
    n = len(hourly)
    while i < n:
        v = hourly[i]
        if v is None or v < threshold:
            i += 1
            continue
        start = i
        while i < n and hourly[i] is not None and hourly[i] >= threshold:
            i += 1
        end = i  # exclusive
        events.append({
            "onset": start,
            "ending": end,
            "duration_h": end - start,
        })
    return events


def _overlap_hours(a_start: int, a_end: int,
                     b_start: int, b_end: int) -> int:
    lo = max(a_start, b_start)
    hi = min(a_end, b_end)
    return max(0, hi - lo)


def match_events(f_events: List[dict], o_events: List[dict],
                  overlap_frac: float = 0.33) -> dict:
    """Greedy match forecast→observed by maximum overlap.

    Returns {
      matches: [{f, o, onset_err, ending_err, duration_err}],
      false_alarms: int,
      missed: int,
    }
    """
    f_remaining = list(range(len(f_events)))
    o_remaining = list(range(len(o_events)))
    matches: List[dict] = []
    while f_remaining:
        fi = f_remaining.pop(0)
        f = f_events[fi]
        best = (-1, -1)  # (overlap, o_idx)
        for oi in o_remaining:
            o = o_events[oi]
            ov = _overlap_hours(f["onset"], f["ending"], o["onset"], o["ending"])
            if ov > best[0]:
                best = (ov, oi)
        if best[0] <= 0:
            continue
        need = overlap_frac * f["duration_h"]
        if best[0] < need:
            continue
        o = o_events[best[1]]
        matches.append({
            "f_onset": f["onset"], "o_onset": o["onset"],
            "f_ending": f["ending"], "o_ending": o["ending"],
            "f_duration": f["duration_h"], "o_duration": o["duration_h"],
            "onset_err_h":    f["onset"] - o["onset"],
            "ending_err_h":   f["ending"] - o["ending"],
            "duration_err_h": f["duration_h"] - o["duration_h"],
            "overlap_h":      best[0],
        })
        o_remaining.remove(best[1])
    false_alarms = len(f_remaining) + 0  # Unmatched f except those we tried
    # Count ACTUAL unmatched forecasts
    matched_f = {m["f_onset"] for m in matches}
    unmatched_f = [f for f in f_events if f["onset"] not in matched_f]
    unmatched_o = [o for o in o_events if o["onset"] not in {m["o_onset"] for m in matches}]
    return {
        "matches":      matches,
        "false_alarms": len(unmatched_f),
        "missed":       len(unmatched_o),
        "n_forecast":   len(f_events),
        "n_observed":   len(o_events),
    }


# -----------------------------------------------------------------------------
# Build matched samples
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    archive = load_archive("hrrr")
    hrrr_by_sd = _hrrr_hourly_by_station_date(archive)

    station_obs: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for s in sorted(set(sd[0] for sd in hrrr_by_sd.keys())):
        station_obs[s] = _load_iem_hourly_by_date(s)

    samples: List[MatchedSample] = []
    for (station, target_date), (hrrr_hourly, init_utc) in hrrr_by_sd.items():
        obs = station_obs.get(station, {}).get(target_date)
        if obs is None:
            continue
        # Require complete obs coverage for the day
        if any(v is None for v in obs):
            continue
        # Require complete forecast coverage for the day
        if any(v is None for v in hrrr_hourly):
            continue

        f_events = detect_events(hrrr_hourly)
        o_events = detect_events(obs)

        issuance_utc = source_availability_utc("hrrr", init_utc)

        # Compute matched results at every tolerance
        match_results: Dict[str, dict] = {}
        for tol_name, tol_frac in MATCHING_TOLERANCES:
            match_results[tol_name] = match_events(f_events, o_events, tol_frac)

        # Observed total (useful to classify days)
        observed_total = sum(v for v in obs if v is not None)

        y, m, d = (int(x) for x in target_date.split("-"))
        day_start_local = datetime(y, m, d, 0, 0, 0, tzinfo=ET)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)

        samples.append(MatchedSample(
            issuance_utc=issuance_utc,
            station=station,
            target_date=target_date,
            valid_start_utc=valid_start,
            valid_end_utc=valid_end,
            forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
            source_inits={"hrrr": init_utc},
            predictions={"hrrr_events_json": json.dumps(f_events),
                          "obs_events_json": json.dumps(o_events)},
            observed=observed_total,
            partition=partition_of_month(target_date[:7]),
            hourly_complete=True,
            meta={
                "match_results": match_results,
                "primary_match_result": match_results[PRIMARY_TOLERANCE_NAME],
                "has_observed_event": bool(o_events),
                "has_forecast_event": bool(f_events),
            },
        ))
    return samples


# -----------------------------------------------------------------------------
# Population metrics for bootstrap
# -----------------------------------------------------------------------------

def _mae_onset_err(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        errs = []
        for s in subs:
            for m in s.meta["match_results"][tol_name]["matches"]:
                errs.append(abs(m["onset_err_h"]))
        if not errs:
            raise ValueError("no matched events for onset MAE")
        return mean(errs)
    return _fn


def _mae_ending_err(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        errs = []
        for s in subs:
            for m in s.meta["match_results"][tol_name]["matches"]:
                errs.append(abs(m["ending_err_h"]))
        if not errs:
            raise ValueError("no matched events for ending MAE")
        return mean(errs)
    return _fn


def _mae_duration_err(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        errs = []
        for s in subs:
            for m in s.meta["match_results"][tol_name]["matches"]:
                errs.append(abs(m["duration_err_h"]))
        if not errs:
            raise ValueError("no matched events for duration MAE")
        return mean(errs)
    return _fn


def _missed_rate(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        missed = observed = 0
        for s in subs:
            missed += s.meta["match_results"][tol_name]["missed"]
            observed += s.meta["match_results"][tol_name]["n_observed"]
        return (missed / observed) if observed else 0.0
    return _fn


def _false_alarm_rate(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        fa = forecast = 0
        for s in subs:
            fa += s.meta["match_results"][tol_name]["false_alarms"]
            forecast += s.meta["match_results"][tol_name]["n_forecast"]
        return (fa / forecast) if forecast else 0.0
    return _fn


def _signed_onset_err(tol_name: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        errs = []
        for s in subs:
            for m in s.meta["match_results"][tol_name]["matches"]:
                errs.append(m["onset_err_h"])
        if not errs:
            raise ValueError("no matched events for signed onset bias")
        return mean(errs)
    return _fn


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def _summarize_partition(subs: List[MatchedSample]) -> dict:
    if not subs:
        return {"skip_reason": "empty partition"}
    entry: dict = {
        "n_samples": len(subs),
        "by_tolerance": {},
    }
    def _zero(subs): return 0.0

    for tol_name, tol_frac in MATCHING_TOLERANCES:
        total_matches = sum(len(s.meta["match_results"][tol_name]["matches"]) for s in subs)
        total_obs_events = sum(s.meta["match_results"][tol_name]["n_observed"] for s in subs)
        total_fcst_events = sum(s.meta["match_results"][tol_name]["n_forecast"] for s in subs)

        tol_entry: dict = {
            "overlap_frac":      tol_frac,
            "n_matched_events":  total_matches,
            "n_observed_events": total_obs_events,
            "n_forecast_events": total_fcst_events,
            "missed_rate":       round(_missed_rate(tol_name)(subs), 4),
            "false_alarm_rate":  round(_false_alarm_rate(tol_name)(subs), 4),
        }
        if total_matches < 3:
            tol_entry["timing_mae"] = {"skip_reason": "fewer than 3 matched events"}
            entry["by_tolerance"][tol_name] = tol_entry
            continue

        boot_onset = calendar_day_block_bootstrap(
            subs, _mae_onset_err(tol_name), _zero,
            block_days=1, n_boot=1000, seed=20261217,
        )
        tol_entry["timing_mae"] = {
            "onset_mae_h":         round(_mae_onset_err(tol_name)(subs), 3),
            "ending_mae_h":        round(_mae_ending_err(tol_name)(subs), 3),
            "duration_mae_h":      round(_mae_duration_err(tol_name)(subs), 3),
            "onset_signed_bias_h": round(_signed_onset_err(tol_name)(subs), 3),
            "boot_onset_ci_lo":    round(boot_onset.get("ci_lo"), 4) if boot_onset.get("ci_lo") is not None else None,
            "boot_onset_ci_hi":    round(boot_onset.get("ci_hi"), 4) if boot_onset.get("ci_hi") is not None else None,
        }
        entry["by_tolerance"][tol_name] = tol_entry
    return entry


def run() -> dict:
    samples = build_samples()
    print(f"[timing] samples: {len(samples)}")
    if not samples:
        return {}

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[timing] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[timing] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    summary: dict = {
        "matching_tolerances": [{"name": n, "overlap_frac": f}
                                 for n, f in MATCHING_TOLERANCES],
        "primary_tolerance":   PRIMARY_TOLERANCE_NAME,
        "trace_threshold_in": THRESHOLD_TRACE,
        "n_samples_total": len(samples),
        "partitions": {},
    }

    for part_label in ("DEV_fall2026", "TRAIN", "VAL"):
        subs = by_partition.get(part_label, [])
        summary["partitions"][part_label] = _summarize_partition(subs)

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[timing] wrote {SUMMARY_PATH.name}")

    for part, entry in summary["partitions"].items():
        if "skip_reason" in entry:
            print(f"== {part}: SKIP ({entry['skip_reason']})")
            continue
        print(f"\n== {part} (n_samples={entry['n_samples']})")
        for tol_name, tol_entry in entry["by_tolerance"].items():
            print(f"  [{tol_name} overlap>={tol_entry['overlap_frac']}]  "
                   f"matched={tol_entry['n_matched_events']}  "
                   f"obs_events={tol_entry['n_observed_events']}  "
                   f"fcst_events={tol_entry['n_forecast_events']}")
            print(f"    missed={tol_entry['missed_rate']:.3f}  "
                   f"FA={tol_entry['false_alarm_rate']:.3f}")
            if "timing_mae" in tol_entry and "onset_mae_h" in tol_entry["timing_mae"]:
                t = tol_entry["timing_mae"]
                print(f"    onset MAE={t['onset_mae_h']:.2f}h  "
                       f"signed bias={t['onset_signed_bias_h']:+.2f}h  "
                       f"ending MAE={t['ending_mae_h']:.2f}h  "
                       f"duration MAE={t['duration_mae_h']:.2f}h")
    return summary


if __name__ == "__main__":
    run()

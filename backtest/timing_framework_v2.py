"""Precipitation timing framework v2 — displacement-aware matching.

Addresses directive #2 audit: "Investigate the framework-verified HRRR
late onset bias and the reported 87% missed-event rate. Audit event
definitions, observation completeness, matching logic, displacement
errors and forecast availability."

v1 (timing_framework.py) matches events by temporal OVERLAP. For
1-2 hour events, a 1-hour onset shift produces zero overlap and
becomes a MISS + FALSE ALARM. This inflates miss/FA rates AND biases
the signed-error distribution of the matched subset (only close-enough
events count).

v2 adds **displacement-aware matching**: a forecast event matches an
observed event iff their ONSET times are within ±K hours, regardless
of whether their intervals overlap. Four tolerances swept:
  1h (very strict), 2h, 3h, 4h (near-same-day events)

Separately reports:
  - matched_count (per tolerance)
  - miss_rate on 0-forecast-event days (structural misses)
  - miss_rate on days with forecast events (displacement-driven misses)
  - signed onset bias at each tolerance

Framework-enforced via MatchedSample + require_integrity_ok +
calendar_day_block_bootstrap.
"""
from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backtest.scientific_verification import (
    MatchedSample,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
)
from backtest.timing_framework import build_samples, detect_events

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "timing_framework_v2_summary.json"

DISPLACEMENT_TOLERANCES_H = (1, 2, 3, 4)


def match_by_onset_displacement(f_events: List[dict], o_events: List[dict],
                                  tol_h: int) -> dict:
    """Greedy match forecast→observed by nearest onset within ±tol_h.

    Returns {matches, false_alarms, missed, n_forecast, n_observed}.
    """
    f_rem = list(range(len(f_events)))
    o_rem = list(range(len(o_events)))
    matches: List[dict] = []
    while f_rem:
        fi = f_rem.pop(0)
        f = f_events[fi]
        best = (None, 10 ** 9)
        for oi in o_rem:
            o = o_events[oi]
            d = abs(f["onset"] - o["onset"])
            if d < best[1]:
                best = (oi, d)
        if best[0] is None or best[1] > tol_h:
            continue
        o = o_events[best[0]]
        matches.append({
            "onset_err_h":    f["onset"] - o["onset"],
            "ending_err_h":   f["ending"] - o["ending"],
            "duration_err_h": f["duration_h"] - o["duration_h"],
        })
        o_rem.remove(best[0])
    matched_f = {m["onset_err_h"] for m in matches}  # not useful; use counts
    return {
        "matches":      matches,
        "false_alarms": len(f_events) - len(matches),
        "missed":       len(o_rem),
        "n_forecast":   len(f_events),
        "n_observed":   len(o_events),
    }


def _summarize(subs: List[MatchedSample]) -> dict:
    if not subs:
        return {"skip_reason": "empty"}

    # Baseline: structural miss accounting (0-forecast-event days)
    structural_missed = 0
    structural_obs_events_on_zero_fcst_days = 0
    structural_fa_on_zero_obs_days = 0
    for s in subs:
        f_ev = json.loads(s.predictions["hrrr_events_json"])
        o_ev = json.loads(s.predictions["obs_events_json"])
        if not f_ev and o_ev:
            structural_missed += len(o_ev)
            structural_obs_events_on_zero_fcst_days += len(o_ev)
        if not o_ev and f_ev:
            structural_fa_on_zero_obs_days += len(f_ev)

    entry: dict = {
        "n_samples": len(subs),
        "structural_miss": {
            "missed_events_on_0fcst_days":  structural_obs_events_on_zero_fcst_days,
            "false_alarm_events_on_0obs_days": structural_fa_on_zero_obs_days,
            "interpretation": (
                "On days HRRR issued ZERO forecast events while obs had events, "
                "every obs event is a miss REGARDLESS of matching logic. "
                "Similarly for days with forecast events but no obs."
            ),
        },
        "by_displacement_tolerance": {},
    }

    for tol_h in DISPLACEMENT_TOLERANCES_H:
        total_matches: List[dict] = []
        total_fa = 0
        total_missed = 0
        total_obs = 0
        total_fcst = 0
        for s in subs:
            f_ev = json.loads(s.predictions["hrrr_events_json"])
            o_ev = json.loads(s.predictions["obs_events_json"])
            r = match_by_onset_displacement(f_ev, o_ev, tol_h)
            total_matches.extend(r["matches"])
            total_fa += r["false_alarms"]
            total_missed += r["missed"]
            total_obs += r["n_observed"]
            total_fcst += r["n_forecast"]
        if not total_matches:
            entry["by_displacement_tolerance"][f"{tol_h}h"] = {
                "matched": 0, "skip_reason": "no matches at this tolerance"
            }
            continue
        onset_mae = mean(abs(m["onset_err_h"]) for m in total_matches)
        onset_signed = mean(m["onset_err_h"] for m in total_matches)
        ending_mae = mean(abs(m["ending_err_h"]) for m in total_matches)
        duration_mae = mean(abs(m["duration_err_h"]) for m in total_matches)

        # Bootstrap the signed onset bias to see if the "late onset"
        # story survives displacement-aware matching.
        def _signed_bias(subs_boot):
            matches = []
            for s in subs_boot:
                f_ev = json.loads(s.predictions["hrrr_events_json"])
                o_ev = json.loads(s.predictions["obs_events_json"])
                r = match_by_onset_displacement(f_ev, o_ev, tol_h)
                matches.extend(r["matches"])
            if not matches:
                raise ValueError("no matches")
            return mean(m["onset_err_h"] for m in matches)

        def _zero(subs_boot): return 0.0

        try:
            boot = calendar_day_block_bootstrap(
                subs, _signed_bias, _zero,
                block_days=1, n_boot=1000, seed=20261217,
            )
            ci_lo = round(boot.get("ci_lo"), 4) if boot.get("ci_lo") is not None else None
            ci_hi = round(boot.get("ci_hi"), 4) if boot.get("ci_hi") is not None else None
            ci_excludes_zero = bool(boot.get("ci_excludes_zero"))
        except (ValueError, ZeroDivisionError):
            ci_lo = ci_hi = None
            ci_excludes_zero = False

        entry["by_displacement_tolerance"][f"{tol_h}h"] = {
            "matched":         len(total_matches),
            "missed":          total_missed,
            "false_alarms":    total_fa,
            "n_forecast":      total_fcst,
            "n_observed":      total_obs,
            "missed_rate":     round(total_missed / total_obs, 4) if total_obs else None,
            "false_alarm_rate": round(total_fa / total_fcst, 4) if total_fcst else None,
            "onset_mae_h":     round(onset_mae, 3),
            "onset_signed_bias_h": round(onset_signed, 3),
            "ending_mae_h":    round(ending_mae, 3),
            "duration_mae_h":  round(duration_mae, 3),
            "boot_bias_ci_lo":      ci_lo,
            "boot_bias_ci_hi":      ci_hi,
            "boot_bias_excludes_0": ci_excludes_zero,
        }
    return entry


def run() -> dict:
    samples = build_samples()
    print(f"[timing-v2] samples: {len(samples)}")
    if not samples:
        return {}
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[timing-v2] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)

    summary: dict = {
        "displacement_tolerances_h": list(DISPLACEMENT_TOLERANCES_H),
        "n_samples_total": len(samples),
        "partitions": {},
    }
    for part in ("DEV_fall2026", "TRAIN", "VAL"):
        summary["partitions"][part] = _summarize(by_partition.get(part, []))

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[timing-v2] wrote {SUMMARY_PATH.name}")

    for part, entry in summary["partitions"].items():
        if "skip_reason" in entry:
            print(f"== {part}: SKIP")
            continue
        print(f"\n== {part} (n_samples={entry['n_samples']})")
        sm = entry["structural_miss"]
        print(f"  structural: missed_obs_on_0fcst_days={sm['missed_events_on_0fcst_days']}  "
               f"false_alarm_on_0obs_days={sm['false_alarm_events_on_0obs_days']}")
        for tol_name, ts in entry["by_displacement_tolerance"].items():
            if "skip_reason" in ts:
                print(f"  tol={tol_name}: SKIP ({ts['skip_reason']})")
                continue
            star = "YES" if ts["boot_bias_excludes_0"] else "no"
            ci_lo = ts["boot_bias_ci_lo"]
            ci_hi = ts["boot_bias_ci_hi"]
            print(f"  tol={tol_name}: matched={ts['matched']}  "
                   f"miss_rate={ts['missed_rate']:.3f}  "
                   f"FA_rate={ts['false_alarm_rate']:.3f}  "
                   f"onset MAE={ts['onset_mae_h']:.2f}h  "
                   f"signed bias={ts['onset_signed_bias_h']:+.2f}h  "
                   f"CI [{ci_lo:+.2f}, {ci_hi:+.2f}]  "
                   f"bias excl 0: {star}")
    return summary


if __name__ == "__main__":
    run()

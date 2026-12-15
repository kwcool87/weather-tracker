"""
isotonic_calibrated_driver.py — fit isotonic calibration ON TOP of
the two-stage Stage-1 probabilities, rolling, walk-forward, per
station. Report Brier before vs after calibration.

For each (station, day) in sorted order:
  1. Collect (raw_p_wet, observed_wet) pairs from EARLIER days only
     (walk-forward, same cutoff discipline as everything else).
  2. Fit isotonic calibration on those pairs.
  3. Apply the fitted calibration to today's raw p_wet.
  4. Score the calibrated p_wet with Brier.

Writes backtest/isotonic_results.jsonl + isotonic_summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.isotonic import fit_isotonic, predict_isotonic
from backtest.precip_metrics import brier, THRESHOLD_TRACE
from backtest.two_stage_precip import walk_forward_two_stage
from backtest.two_stage_driver import _station_rows_for_leadzero
from backtest.precip_harness import daily_apcp_in
from backtest.archive_loader import load_archive, load_observations

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "isotonic_summary.json"
RESULTS_LOG  = ROOT / "backtest" / "isotonic_results.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_CAL_TRAIN = 25   # minimum (raw_p, obs) pairs before calibration is trusted


def run():
    archive = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily = daily_apcp_in(archive)
    obs = load_observations()

    per_station_summary = {}
    all_rows = []

    for station in sorted(obs.keys()):
        rows = _station_rows_for_leadzero(daily, station)
        if not rows:
            continue
        scored = walk_forward_two_stage(rows, obs[station], threshold=THRESHOLD_TRACE)
        scored = [s for s in scored if s["p_wet"] is not None]
        if len(scored) < MIN_CAL_TRAIN + 10:
            continue

        # Sort by target_date for walk-forward
        scored.sort(key=lambda s: s["target_date"])

        # For each day i ≥ MIN_CAL_TRAIN, fit isotonic on (p_raw, obs_wet) for days 0..i-1
        calibrated_p = []
        obs_wet_cal = []
        raw_p_cal = []
        for i, s in enumerate(scored):
            if i < MIN_CAL_TRAIN:
                continue
            train_x = [t["p_wet"] for t in scored[:i]]
            train_y = [1.0 if t["observed_in"] > THRESHOLD_TRACE else 0.0
                        for t in scored[:i]]
            cal = fit_isotonic(train_x, train_y)
            p_cal = predict_isotonic(cal, s["p_wet"])
            o_wet = 1.0 if s["observed_in"] > THRESHOLD_TRACE else 0.0
            calibrated_p.append(p_cal)
            raw_p_cal.append(s["p_wet"])
            obs_wet_cal.append(o_wet)
            all_rows.append({
                "station": station,
                "target_date": s["target_date"],
                "raw_p_wet":  s["p_wet"],
                "cal_p_wet":  round(p_cal, 4),
                "observed_wet": o_wet,
                "n_cal_train": i,
            })

        per_station_summary[station] = {
            "n": len(calibrated_p),
            "brier_stage1_raw":        round(brier(raw_p_cal,     obs_wet_cal), 4),
            "brier_stage1_calibrated": round(brier(calibrated_p, obs_wet_cal), 4),
        }

    with open(RESULTS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")

    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_summary.keys()),
        "summary":  per_station_summary,
        "n_rows":   len(all_rows),
    }, indent=2))

    print(f"\n=== Isotonic-calibrated Stage-1 vs raw Stage-1 Brier ===\n")
    print(f"{'Station':<6} {'N':>4}   {'raw Brier':>10}  {'calibrated':>10}  {'Δ':>9}")
    print("-" * 50)
    for station in sorted(per_station_summary.keys()):
        rec = per_station_summary[station]
        delta = rec["brier_stage1_calibrated"] - rec["brier_stage1_raw"]
        print(f"{station:<6} {rec['n']:>4}   "
              f"{rec['brier_stage1_raw']:>10.4f}  "
              f"{rec['brier_stage1_calibrated']:>10.4f}  "
              f"{delta:>+9.4f}")


if __name__ == "__main__":
    run()

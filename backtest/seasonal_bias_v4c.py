"""
seasonal_bias_v4c.py — month-of-year stratified bias correction for
temperature on the LIVE tracker dataset.

The directive explicitly calls for "seasonally dependent bias correction"
as an unmet variant. We have Sep 30 - Dec 5 (over 2 months of data) in
the live tracker, with 6 sources tracked per day across multiple leads.

Procedure:
  Walk-forward per station (one station here: the live tracker's
  FTCY equivalent):
  1. From training (target_date before current) compute mean bias per
     (source, month, variable).
  2. Fall back to overall bias when month has < MIN_PER_MONTH training.
  3. Apply to current day's forecast.
  4. Score against raw and unconditional-bias V1b.

Variants compared:
  raw               : no correction
  v1b_unconditional : overall mean bias
  v4c_month_bias    : month-stratified mean bias

Purely additive — doesn't try to interact with skill weighting.
Isolates the "does month matter" question.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = ROOT / "data" / "forecasts.json"
ACTUALS   = ROOT / "data" / "actuals.json"
SUMMARY_PATH = ROOT / "backtest" / "seasonal_bias_summary.json"

MIN_TRAIN_N = 30
MIN_PER_MONTH = 5
TARGET_VARS = ["high", "low"]


def _month_of(date_iso: str) -> int:
    return datetime.fromisoformat(date_iso).month


def run():
    forecasts = json.loads(FORECASTS.read_text())
    actuals   = json.loads(ACTUALS.read_text())

    # Build (target_date, source, lead, variable, forecast_value, actual_value)
    tuples = []
    for f in forecasts:
        td = f.get("target_date")
        if td not in actuals:
            continue
        for v in TARGET_VARS:
            fv = f.get(v)
            av = actuals[td].get(v)
            if fv is None or av is None:
                continue
            tuples.append({
                "target_date": td,
                "source":      f["source"],
                "lead":        f["lead_days"],
                "variable":    v,
                "forecast":    fv,
                "actual":      av,
            })
    tuples.sort(key=lambda t: t["target_date"])

    # Walk-forward per (source, lead, variable)
    results = defaultdict(lambda: {
        "raw_errs": [], "v1b_errs": [], "v4c_errs": [],
    })
    chronological_biases = defaultdict(list)
    # chronological_biases[(source, lead, var)] = list of (date, month, bias)

    for t in tuples:
        key = (t["source"], t["lead"], t["variable"])
        biases_hist = chronological_biases[key]
        if len(biases_hist) >= MIN_TRAIN_N:
            overall = mean(b[2] for b in biases_hist)
            # Month-specific bias
            cur_month = _month_of(t["target_date"])
            month_biases = [b[2] for b in biases_hist if b[1] == cur_month]
            if len(month_biases) >= MIN_PER_MONTH:
                month_bias = mean(month_biases)
            else:
                month_bias = overall
            raw_err = t["forecast"] - t["actual"]
            v1b_err = (t["forecast"] - overall) - t["actual"]
            v4c_err = (t["forecast"] - month_bias) - t["actual"]
            results[key]["raw_errs"].append(raw_err)
            results[key]["v1b_errs"].append(v1b_err)
            results[key]["v4c_errs"].append(v4c_err)
        biases_hist.append((t["target_date"], _month_of(t["target_date"]),
                             t["forecast"] - t["actual"]))

    # Per (source, lead, variable) summary
    rows = []
    for (source, lead, variable), rec in results.items():
        raw_mae = mean(abs(e) for e in rec["raw_errs"]) if rec["raw_errs"] else None
        v1b_mae = mean(abs(e) for e in rec["v1b_errs"]) if rec["v1b_errs"] else None
        v4c_mae = mean(abs(e) for e in rec["v4c_errs"]) if rec["v4c_errs"] else None
        if raw_mae is None or len(rec["raw_errs"]) < 15:
            continue
        rows.append({
            "source": source, "lead": lead, "variable": variable,
            "n": len(rec["raw_errs"]),
            "raw_mae": round(raw_mae, 3),
            "v1b_mae": round(v1b_mae, 3),
            "v4c_mae": round(v4c_mae, 3),
            "v4c_vs_v1b": round(v4c_mae - v1b_mae, 3),
            "v4c_vs_raw": round(v4c_mae - raw_mae, 3),
        })

    # Aggregate: how many cells does V4c beat V1b and raw?
    better_v1b = sum(1 for r in rows if r["v4c_vs_v1b"] < -0.01)
    worse_v1b  = sum(1 for r in rows if r["v4c_vs_v1b"] >  0.01)
    tied_v1b   = len(rows) - better_v1b - worse_v1b

    agg = {
        "n_cells":     len(rows),
        "v4c_better_than_v1b":  better_v1b,
        "v4c_worse_than_v1b":   worse_v1b,
        "v4c_tied_with_v1b":    tied_v1b,
        "median_v4c_vs_v1b":    round(
            sorted(r["v4c_vs_v1b"] for r in rows)[len(rows) // 2], 3) if rows else None,
    }

    SUMMARY_PATH.write_text(json.dumps({
        "aggregate": agg,
        "rows":      sorted(rows, key=lambda r: (r["variable"], r["source"], r["lead"])),
    }, indent=2))

    print("\n=== V4c monthly bias vs V1b unconditional bias (temperature) ===\n")
    print(f"Aggregate over {agg['n_cells']} (source, lead, variable) cells:")
    print(f"  V4c beats V1b by >=0.01°F MAE: {better_v1b}")
    print(f"  V4c worse by >=0.01°F:         {worse_v1b}")
    print(f"  Tied within 0.01°F:            {tied_v1b}")
    print(f"  Median ΔMAE (V4c - V1b):       {agg['median_v4c_vs_v1b']:+.3f}°F")
    print()
    print(f"{'Source':<9} {'Var':<5} {'Lead':>4} {'N':>4} {'Raw':>6} "
          f"{'V1b':>6} {'V4c':>6} {'ΔvsV1b':>8}")
    print("-" * 56)
    for r in sorted(rows, key=lambda r: (r["variable"], r["source"], r["lead"])):
        mark = " *better" if r["v4c_vs_v1b"] < -0.01 else (
               " *worse" if r["v4c_vs_v1b"] > 0.01 else "")
        print(f"{r['source']:<9} {r['variable']:<5} {r['lead']:>4} "
              f"{r['n']:>4} {r['raw_mae']:>6.2f} {r['v1b_mae']:>6.2f} "
              f"{r['v4c_mae']:>6.2f} {r['v4c_vs_v1b']:>+8.3f}{mark}")


if __name__ == "__main__":
    run()

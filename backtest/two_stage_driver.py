"""
two_stage_driver.py — drive `two_stage_precip.walk_forward_two_stage`
against existing daily HRRR APCP + MRMS observations, score the
compound forecast and its stage-1 probability separately.

Reports per station:
  - raw HRRR daily MAE, POD/FAR/CSI, Brier at 0.01"
  - stage-1 logistic P(wet) Brier
  - compound forecast MAE
  - occurrence-skill delta vs raw

Writes backtest/two_stage_results.jsonl + two_stage_summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.two_stage_precip import walk_forward_two_stage
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, brier,
    THRESHOLD_TRACE,
)
from backtest.precip_harness import (
    daily_apcp_in, MIN_COVERAGE_HOURS, THRESHOLDS,
)
from backtest.archive_loader import load_archive, load_observations

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "two_stage_results.jsonl"
SUMMARY_PATH = ROOT / "backtest" / "two_stage_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _station_rows_for_leadzero(daily_by_init, station):
    """Flatten {(station, init): {day: {accum,n_hours}}} to [{target_date, forecast_in}] for lead 0."""
    rows = []
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_local = datetime.fromisoformat(init_iso).astimezone(ET).strftime("%Y-%m-%d")
        for day, bucket in by_day.items():
            if bucket["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            if day != init_local:
                continue   # lead 0 only for this driver (fxx 1-24 limitation)
            rows.append({
                "target_date": day,
                "forecast_in": bucket["accum_in"],
            })
    return rows


def run():
    archive = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily = daily_apcp_in(archive)
    obs = load_observations()

    results_by_station = {}
    with open(RESULTS_LOG, "w") as fp:
        for station in sorted({r["station_id"] for r in archive}):
            if station not in obs:
                continue
            rows = _station_rows_for_leadzero(daily, station)
            if not rows:
                continue
            scored = walk_forward_two_stage(rows, obs[station], threshold=THRESHOLD_TRACE)
            for s in scored:
                s["station"] = station
                fp.write(json.dumps(s) + "\n")
            results_by_station[station] = scored

    # Summarise per station
    summary = {}
    for station, scored in results_by_station.items():
        if len(scored) < 15:
            continue
        raw_fs    = [s["raw_forecast_in"] for s in scored]
        obs_vals  = [s["observed_in"] for s in scored]
        p_wets    = [s["p_wet"] for s in scored if s["p_wet"] is not None]
        obs_wet   = [1.0 if s["observed_in"] > THRESHOLD_TRACE else 0.0
                     for s in scored if s["p_wet"] is not None]
        compounds = [s["compound_forecast_in"] for s in scored
                      if s["compound_forecast_in"] is not None]
        obs_for_compound = [s["observed_in"] for s in scored
                              if s["compound_forecast_in"] is not None]
        ct_raw = contingency_table(raw_fs, obs_vals, THRESHOLD_TRACE)
        # Deterministic Brier on raw (treat forecast > thr as prob 1)
        raw_ps = [1.0 if f > THRESHOLD_TRACE else 0.0 for f in raw_fs]
        raw_bin_obs = [1.0 if o > THRESHOLD_TRACE else 0.0 for o in obs_vals]

        rec = {
            "station": station,
            "n": len(scored),
            "raw": {
                "mae":      round(mae(raw_fs, obs_vals), 4),
                "bias":     round(bias(raw_fs, obs_vals), 4),
                "pod":      round(pod(ct_raw), 4) if pod(ct_raw) == pod(ct_raw) else None,
                "far":      round(far(ct_raw), 4) if far(ct_raw) == far(ct_raw) else None,
                "csi":      round(csi(ct_raw), 4) if csi(ct_raw) == csi(ct_raw) else None,
                "brier_det": round(brier(raw_ps, raw_bin_obs), 4),
            },
            "two_stage": {
                # Stage-1 probabilistic Brier (the gain over raw's
                # deterministic Brier is what we're hoping to see)
                "stage1_brier": round(brier(p_wets, obs_wet), 4) if p_wets else None,
                # Compound-forecast MAE (on days where both stages fit)
                "compound_mae": round(mae(compounds, obs_for_compound), 4) if compounds else None,
                "n_with_compound": len(compounds),
            },
        }
        summary[station] = rec

    SUMMARY_PATH.write_text(json.dumps({
        "n_rows":    sum(len(v) for v in results_by_station.values()),
        "stations":  sorted(summary.keys()),
        "summary":   summary,
    }, indent=2))

    print(f"\n=== Two-stage precipitation vs raw HRRR (lead 0 only) ===\n")
    print(f"{'Station':<6} {'N':>4}   "
          f"{'raw MAE':>8} {'raw Brier':>10}   "
          f"{'stage1 Brier':>13} {'compound MAE':>13} {'Δ Brier':>9}")
    print("-" * 85)
    for station, rec in sorted(summary.items()):
        r = rec["raw"]; t = rec["two_stage"]
        delta = None
        if t["stage1_brier"] is not None:
            delta = r["brier_det"] - t["stage1_brier"]
        print(f"{station:<6} {rec['n']:>4}   "
              f"{r['mae']:>8.4f} {r['brier_det']:>10.4f}   "
              f"{(t['stage1_brier'] if t['stage1_brier'] is not None else '—'):>13}"
              f" {(t['compound_mae']   if t['compound_mae']   is not None else '—'):>13}"
              f" {(f'{delta:+.4f}' if delta is not None else '—'):>9}")


if __name__ == "__main__":
    run()

"""
gefs_mean_driver.py — evaluate GEFS ensemble-mean APCP vs daily obs.

Scope: 2026-11-01 → 2026-11-14 pilot acquisition. Lead 0 only
(target_date == init_local_day). Daily totals from the 6-hour
window decoding in apcp_semantics._gefs_mean_hourly.

Compares against HRRR raw, GFS raw, and observed on the same
matched target dates.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "gefs_mean_summary.json"
ROWS_LOG     = ROOT / "backtest" / "gefs_mean_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _lead_zero_forecasts(daily_by_init: dict, station: str) -> dict[str, float]:
    """For each init with init-local-day == target, return the day's forecast."""
    out = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 3)
    return out


def _score(preds, obs):
    tt = contingency_table(preds, obs, THRESHOLD_TRACE)
    return {
        "mae":        round(mae(preds, obs), 4),
        "bias":       round(bias(preds, obs), 4),
        "pod_trace":  round(pod(tt), 3),
        "far_trace":  round(far(tt), 3),
        "csi_trace":  round(csi(tt), 3),
    }


def run():
    daily_by_model = {}
    for model in ("hrrr", "gfs", "gefs_mean"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)

    obs = load_observations()

    all_rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        fx = {m: _lead_zero_forecasts(daily_by_model[m], station)
              for m in ("hrrr", "gfs", "gefs_mean")}
        common = sorted(
            set(fx["hrrr"].keys())
            & set(fx["gfs"].keys())
            & set(fx["gefs_mean"].keys())
            & {d for d, r in obs[station].items() if r.get("precip_in") is not None}
        )
        if len(common) < 5:
            continue

        preds = {"hrrr": [], "gfs": [], "gefs_mean": [],
                 "equal_blend_3": []}
        actual = []
        for d in common:
            p_h = fx["hrrr"][d]
            p_g = fx["gfs"][d]
            p_m = fx["gefs_mean"][d]
            o   = obs[station][d]["precip_in"]
            preds["hrrr"].append(p_h)
            preds["gfs"].append(p_g)
            preds["gefs_mean"].append(p_m)
            preds["equal_blend_3"].append((p_h + p_g + p_m) / 3.0)
            actual.append(o)
            all_rows.append({
                "station": station, "target_date": d,
                "hrrr": p_h, "gfs": p_g, "gefs_mean": p_m,
                "observed": o,
            })

        per_station[station] = {"n": len(common)}
        for name, p in preds.items():
            per_station[station][name] = _score(p, actual)

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "window": "2026-11-01 → 2026-11-14 pilot",
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== GEFS mean vs HRRR / GFS at 4 replica stations, lead 0 ===\n")
    print(f"{'Station':<8} {'Variant':<15} {'N':>4} {'MAE':>7} {'Bias':>8} "
          f"{'CSI_tr':>7}")
    print("-" * 55)
    for st in sorted(per_station.keys()):
        rec = per_station[st]
        n = rec["n"]
        for name in ("hrrr", "gfs", "gefs_mean", "equal_blend_3"):
            v = rec[name]
            print(f"{st:<8} {name:<15} {n:>4} {v['mae']:>7.4f} "
                  f"{v['bias']:>+8.4f} {v['csi_trace']:>7.2f}")
        print()


if __name__ == "__main__":
    run()

"""
lead_aware_blend.py — lead-aware precipitation model selection.

Per PR #36, HRRR wins at lead 0 and GFS wins at lead 1 at 3/4 replica
stations. The equal_blend was competitive but not clearly better. The
natural next question: does a lead-aware selector beat per-lead raw
and beat equal_blend?

Variants (all scored against the same matched sample per lead):
  hrrr_raw        : HRRR at every lead
  gfs_raw         : GFS at every lead
  equal_blend     : 0.5*(HRRR + GFS)
  lead_selector   : HRRR at lead 0; GFS at lead >= 1
  skill_weighted  : weight ∝ 1/(training MAE + 0.05), per-lead, shrunk

At lead 2 GFS is the only model with forecasts, so all variants reduce
to GFS. We still report it for consistency.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "lead_aware_blend_summary.json"
ROWS_LOG     = ROOT / "backtest" / "lead_aware_blend_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 15
SHRINK_K    = 15
REG_MAE     = 0.05


def _forecast_at_lead(daily_by_init: dict, station: str, lead: int) -> dict[str, float]:
    out = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).date()
        target_date = (init_local + timedelta(days=lead)).strftime("%Y-%m-%d")
        bucket = by_day.get(target_date)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        if target_date in out:
            continue
        out[target_date] = round(bucket["accum_in"], 3)
    return out


def _score(preds, obs):
    tt = contingency_table(preds, obs, THRESHOLD_TRACE)
    return {
        "n":   len(preds),
        "mae": round(mae(preds, obs), 4),
        "bias": round(bias(preds, obs), 4),
        "pod_trace":  round(pod(tt), 3),
        "far_trace":  round(far(tt), 3),
        "csi_trace":  round(csi(tt), 3),
    }


def run():
    daily_by_model = {}
    for model in ("hrrr", "gfs"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)
    obs = load_observations()

    all_rows = []
    per_station_lead = {}

    for station in sorted(obs.keys()):
        per_station_lead[station] = {}
        for lead in (0, 1, 2):
            hrrr_fx = _forecast_at_lead(daily_by_model["hrrr"], station, lead)
            gfs_fx  = _forecast_at_lead(daily_by_model["gfs"],  station, lead)

            # Matched population: both models + observation
            if lead < 2:
                common = sorted(
                    set(hrrr_fx.keys()) & set(gfs_fx.keys())
                    & {d for d, r in obs[station].items() if r.get("precip_in") is not None}
                )
            else:
                # HRRR drops; use GFS matched
                common = sorted(
                    set(gfs_fx.keys())
                    & {d for d, r in obs[station].items() if r.get("precip_in") is not None}
                )
            if len(common) < MIN_TRAIN_N + 5:
                continue

            variants = {
                "hrrr_raw": [], "gfs_raw": [],
                "equal_blend": [], "lead_selector": [], "skill_weighted": [],
            }
            actual: list[float] = []
            running_err_h: list[float] = []
            running_err_g: list[float] = []

            for i, d in enumerate(common):
                f_h = hrrr_fx.get(d)
                f_g = gfs_fx[d]
                o   = obs[station][d]["precip_in"]

                if i < MIN_TRAIN_N:
                    # Still training; skip scoring but update running
                    if f_h is not None:
                        running_err_h.append(abs(f_h - o))
                    running_err_g.append(abs(f_g - o))
                    continue

                # Select variants
                if f_h is None:
                    # Lead 2: no HRRR
                    p_hrrr = f_g
                    p_equal = f_g
                    p_lead_selector = f_g
                    # skill_weighted degenerates to GFS when HRRR unavailable
                    p_skill = f_g
                else:
                    p_hrrr = f_h
                    p_equal = (f_h + f_g) / 2.0
                    p_lead_selector = f_h if lead == 0 else f_g

                    # Skill-weighted — walk-forward training
                    mae_h = mean(running_err_h) if running_err_h else 0.5
                    mae_g = mean(running_err_g) if running_err_g else 0.5
                    w_h_raw = 1.0 / (mae_h + REG_MAE)
                    w_g_raw = 1.0 / (mae_g + REG_MAE)
                    n_train = len(running_err_h) if running_err_h else 1
                    alpha = n_train / (n_train + SHRINK_K)
                    w_h = alpha * w_h_raw / (w_h_raw + w_g_raw) + (1 - alpha) * 0.5
                    w_g = 1.0 - w_h
                    p_skill = w_h * f_h + w_g * f_g

                variants["hrrr_raw"].append(p_hrrr)
                variants["gfs_raw"].append(f_g)
                variants["equal_blend"].append(p_equal)
                variants["lead_selector"].append(p_lead_selector)
                variants["skill_weighted"].append(p_skill)
                actual.append(o)

                all_rows.append({
                    "station": station, "lead": lead, "target_date": d,
                    "hrrr": f_h, "gfs": f_g, "observed": o,
                    "lead_selector_pred": p_lead_selector,
                })

                # Update running after scoring
                if f_h is not None:
                    running_err_h.append(abs(f_h - o))
                running_err_g.append(abs(f_g - o))

            if len(actual) < 5:
                continue

            per_station_lead[station][str(lead)] = {
                name: _score(preds, actual)
                for name, preds in variants.items()
            }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_lead.keys()),
        "per_station_lead": per_station_lead,
    }, indent=2))

    print("\n=== Lead-aware HRRR+GFS blending at leads 0, 1, 2 ===\n")
    print(f"{'Station':<8} {'Lead':>4} {'Variant':<16} {'N':>4} {'MAE':>7} "
          f"{'Bias':>8} {'CSI_tr':>7}")
    print("-" * 66)
    for st in sorted(per_station_lead.keys()):
        for lead in ("0", "1", "2"):
            lead_rec = per_station_lead[st].get(lead, {})
            if not lead_rec:
                continue
            for name in ("hrrr_raw", "gfs_raw", "equal_blend",
                         "lead_selector", "skill_weighted"):
                v = lead_rec.get(name)
                if not v:
                    continue
                print(f"{st:<8} {lead:>4} {name:<16} {v['n']:>4} "
                      f"{v['mae']:>7.4f} {v['bias']:>+8.4f} "
                      f"{v['csi_trace']:>7.2f}")
            print()


if __name__ == "__main__":
    run()

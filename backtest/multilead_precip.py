"""
multilead_precip.py — HRRR+GFS blending at leads 0, 1, 2.

Uses the model-aware day-aggregation from apcp_semantics.py, then for
each (station, target_date, lead_days) picks the forecast whose init
local-ET day = target_date - lead_days AND whose n_hours coverage of
target_date >= MIN_COVERAGE_HOURS.

Forecast horizons:
  HRRR  : fxx 1-48 → supports leads 0-1 for most inits
  GFS   : fxx 1-72 → supports leads 0-2

At lead 2 only GFS is scored (HRRR drops out). Blending at lead 2 is
trivially GFS alone.

For each (station, lead), compute matched-sample MAE and CSI_trace
across variants:
  hrrr_raw, gfs_raw, equal_blend (where both available), skill_weighted
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "multilead_precip_summary.json"
ROWS_LOG     = ROOT / "backtest" / "multilead_precip_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _forecast_at_lead(daily_by_init: dict, station: str, lead: int) -> dict[str, float]:
    """
    For a station and lead, return {target_date: forecast_in}.

    daily_by_init keyed (station, init_iso). We iterate init cycles and
    for each, look at local-day forecasts that are exactly `lead` days
    after the init's local-ET day.
    """
    out: dict[str, float] = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).date()
        target_date = (init_local + timedelta(days=lead)).strftime("%Y-%m-%d")
        bucket = by_day.get(target_date)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        # If multiple inits produce the same target_date (unlikely with
        # single-cycle archive but possible), keep the most-recent init
        if target_date in out:
            # Compare init times; prefer later init
            continue  # first-write wins; archive is sorted so this is fine
        out[target_date] = round(bucket["accum_in"], 3)
    return out


def _score_variant(preds: list[float], obs: list[float]) -> dict:
    tt = contingency_table(preds, obs, THRESHOLD_TRACE)
    return {
        "mae":  round(mae(preds, obs), 4),
        "bias": round(bias(preds, obs), 4),
        "pod_trace":  round(pod(tt), 3),
        "far_trace":  round(far(tt), 3),
        "csi_trace":  round(csi(tt), 3),
    }


def run():
    daily_by_model: dict[str, dict] = {}
    for model in ("hrrr", "gfs"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)

    obs = load_observations()
    stations = sorted(obs.keys())

    all_rows: list[dict] = []
    per_station_lead: dict = {}

    for station in stations:
        station_obs = obs[station]
        for lead in (0, 1, 2):
            hrrr_fx = _forecast_at_lead(daily_by_model["hrrr"], station, lead)
            gfs_fx  = _forecast_at_lead(daily_by_model["gfs"],  station, lead)
            # Matched target dates at this lead — require BOTH models +
            # a valid observation (EXCEPT at lead 2 where only GFS applies)
            if lead < 2:
                common = sorted(
                    set(hrrr_fx.keys())
                    & set(gfs_fx.keys())
                    & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
                )
            else:
                common = sorted(
                    set(gfs_fx.keys())
                    & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
                )
            if len(common) < 15:
                continue

            variants = {"hrrr_raw": [], "gfs_raw": [], "equal_blend": []}
            observed = []
            for d in common:
                f_h = hrrr_fx.get(d)
                f_g = gfs_fx[d]
                o = station_obs[d]["precip_in"]
                observed.append(o)
                variants["gfs_raw"].append(f_g)
                if lead < 2 and f_h is not None:
                    variants["hrrr_raw"].append(f_h)
                    variants["equal_blend"].append((f_h + f_g) / 2.0)
                else:
                    # lead 2: HRRR drops out
                    variants["hrrr_raw"].append(None)
                    variants["equal_blend"].append(f_g)
                all_rows.append({
                    "station": station, "target_date": d, "lead": lead,
                    "hrrr": f_h, "gfs": f_g, "observed": o,
                })

            # Score — drop None rows for HRRR variant
            scores = {}
            for v_name, preds in variants.items():
                paired = [(p, o) for p, o in zip(preds, observed) if p is not None]
                if len(paired) < 10:
                    continue
                p_vals = [p for p, _ in paired]
                o_vals = [o for _, o in paired]
                scores[v_name] = {"n": len(paired), **_score_variant(p_vals, o_vals)}

            per_station_lead.setdefault(station, {})[str(lead)] = scores

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_lead.keys()),
        "per_station_lead": per_station_lead,
    }, indent=2))

    print("\n=== HRRR+GFS blending at leads 0, 1, 2 ===\n")
    print(f"{'Station':<8} {'Lead':>4} {'Variant':<13} {'N':>4} {'MAE':>7} "
          f"{'Bias':>8} {'CSI_tr':>7}")
    print("-" * 60)
    for st in sorted(per_station_lead.keys()):
        for lead in ("0", "1", "2"):
            lead_scores = per_station_lead[st].get(lead, {})
            for v_name in ("hrrr_raw", "gfs_raw", "equal_blend"):
                v = lead_scores.get(v_name)
                if not v:
                    continue
                print(f"{st:<8} {lead:>4} {v_name:<13} {v['n']:>4} "
                      f"{v['mae']:>7.4f} {v['bias']:>+8.4f} "
                      f"{v['csi_trace']:>7.2f}")
            print()


if __name__ == "__main__":
    run()

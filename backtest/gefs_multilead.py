"""
gefs_multilead.py — GEFS mean precipitation MAE across leads 0-7.

GEFS archive covers fxx 0-240 so we can measure how GEFS's advantage
holds up at longer leads. Compares against GFS (lead 0-2 only; HRRR
drops at lead 2+).

Per-lead matched sample at each of the 4 stations with observations.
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
SUMMARY_PATH = ROOT / "backtest" / "gefs_multilead_summary.json"
ROWS_LOG     = ROOT / "backtest" / "gefs_multilead_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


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
        "csi_trace": round(csi(tt), 3),
    }


def run():
    daily_by_model = {}
    for model in ("gefs_mean", "gfs"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)
    obs = load_observations()

    per_station_lead = {}
    for station in sorted(obs.keys()):
        per_station_lead[station] = {}
        for lead in range(0, 8):
            gefs_fx = _forecast_at_lead(daily_by_model["gefs_mean"], station, lead)
            gfs_fx  = _forecast_at_lead(daily_by_model["gfs"], station, lead)

            # Matched: GEFS + obs; GFS included where available
            common_gefs = sorted(
                set(gefs_fx.keys())
                & {d for d, r in obs[station].items() if r.get("precip_in") is not None}
            )
            if len(common_gefs) < 10:
                continue

            gefs_preds = [gefs_fx[d] for d in common_gefs]
            actual = [obs[station][d]["precip_in"] for d in common_gefs]
            rec = {
                "n_gefs": len(common_gefs),
                "gefs_mean": _score(gefs_preds, actual),
            }

            # GFS comparison (only when both available)
            common_both = [d for d in common_gefs if d in gfs_fx]
            if len(common_both) >= 10:
                g_preds = [gfs_fx[d] for d in common_both]
                g_actual = [obs[station][d]["precip_in"] for d in common_both]
                rec["gfs_matched"] = _score(g_preds, g_actual)

            per_station_lead[station][str(lead)] = rec

    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_lead.keys()),
        "per_station_lead": per_station_lead,
    }, indent=2))

    print("\n=== GEFS mean precipitation MAE across leads 0-7 ===\n")
    print(f"{'Station':<8} {'Lead':>4} {'N':>4} {'GEFS MAE':>9} {'GEFS Bias':>10} "
          f"{'GFS MAE':>8} {'ΔvsGFS':>8}  {'CSI':>5}")
    print("-" * 70)
    for st in sorted(per_station_lead.keys()):
        for lead in range(0, 8):
            rec = per_station_lead[st].get(str(lead))
            if not rec:
                continue
            gm = rec["gefs_mean"]
            gf = rec.get("gfs_matched")
            gfs_str = f"{gf['mae']:>8.4f}" if gf else f"{'—':>8}"
            delta = (gm["mae"] - gf["mae"]) if gf else None
            delta_str = f"{delta:>+8.4f}" if delta is not None else f"{'—':>8}"
            print(f"{st:<8} {lead:>4} {gm['n']:>4} {gm['mae']:>9.4f} "
                  f"{gm['bias']:>+10.4f} {gfs_str} {delta_str}  "
                  f"{gm['csi_trace']:>5.2f}")
        print()


if __name__ == "__main__":
    run()

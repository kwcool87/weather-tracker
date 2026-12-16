"""
temp_lead_dependence.py — how does HRRR temperature MAE change with
forecast lead, and does per-lead V1b bias correction maintain its
improvement at longer leads?

Directive priority: "Forecast lead time" listed as a potential
predictor of model errors.

Procedure:
  For each (station, lead in {0, 1}):
  1. For each init cycle, find the daily high/low whose local-ET day
     is exactly `lead` days after the init day.
  2. Walk-forward with MIN_TRAIN_N=25 per lead.
  3. Report raw and V1b MAE per (station, lead).
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.conditional_bias_temperature import _daily_tmp_from_hrrr
from backtest.nbm_temperature_driver import _daily_tmp_from_nbm

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "temp_lead_dependence_summary.json"
ROWS_LOG     = ROOT / "backtest" / "temp_lead_dependence_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 25


def _forecasts_at_lead(daily: dict, station: str, variable: str,
                        lead: int) -> dict[str, float]:
    """{target_date: value} where target_date = init_local_day + lead."""
    out = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).date()
        target = (init_local + timedelta(days=lead)).strftime("%Y-%m-%d")
        bucket = by_day.get(target)
        if not bucket:
            continue
        if target in out:
            continue
        out[target] = bucket[variable]
    return out


def _walk_forward(ordered: list[dict]) -> list[float]:
    """Apply walk-forward unconditional bias correction."""
    out = []
    biases = []
    for r in ordered:
        if len(biases) < MIN_TRAIN_N:
            out.append(r["forecast"])
        else:
            out.append(r["forecast"] - mean(biases))
        biases.append(r["forecast"] - r["observed"])
    return out


def _mae(errs):
    return sum(abs(e) for e in errs) / len(errs) if errs else 0.0


def run():
    hrrr_arch = load_archive("hrrr")
    nbm_arch = load_archive("nbm")
    hrrr_daily = _daily_tmp_from_hrrr(hrrr_arch)
    nbm_daily  = _daily_tmp_from_nbm(nbm_arch)
    obs = load_observations()

    per_station = {}
    all_rows = []

    # HRRR only covers lead 0 (fxx 1-24). NBM covers leads 0-1 (fxx 1-48).
    # Use each model where applicable.
    sources = {"hrrr": hrrr_daily, "nbm": nbm_daily}
    model_lead_support = {"hrrr": (0,), "nbm": (0, 1)}

    for station in sorted(obs.keys()):
        per_station[station] = {}
        station_obs = obs[station]
        for variable, obs_key in (("high_f", "high"), ("low_f", "low")):
            per_station[station][variable] = {}
            for model, tmp_daily in sources.items():
              for lead in model_lead_support[model]:
                fx = _forecasts_at_lead(tmp_daily, station, variable, lead)
                common = sorted(
                    set(fx.keys())
                    & {d for d, r in station_obs.items() if r.get(obs_key) is not None}
                )
                if len(common) < MIN_TRAIN_N + 10:
                    continue

                ordered = [{"forecast": fx[d], "observed": station_obs[d][obs_key]}
                            for d in common]
                v1b_preds = _walk_forward(ordered)
                raw_errs, v1b_errs = [], []
                for i, d in enumerate(common):
                    if i < MIN_TRAIN_N:
                        continue
                    o = station_obs[d][obs_key]
                    raw_errs.append(fx[d] - o)
                    v1b_errs.append(v1b_preds[i] - o)
                    all_rows.append({
                        "station": station, "variable": variable, "lead": lead,
                        "model": model, "target_date": d, "forecast": fx[d],
                        "v1b":  round(v1b_preds[i], 2), "observed": o,
                    })
                per_station[station][variable][f"{model}_lead_{lead}"] = {
                    "n":        len(raw_errs),
                    "raw_mae":  round(_mae(raw_errs), 3),
                    "v1b_mae":  round(_mae(v1b_errs), 3),
                    "raw_bias": round(mean(raw_errs), 3),
                    "v1b_bias": round(mean(v1b_errs), 3),
                    "improvement": round(_mae(raw_errs) - _mae(v1b_errs), 3),
                }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Temperature MAE: lead 0 vs lead 1 (HRRR + NBM) ===\n")
    print(f"{'Var':<7} {'Station':<8} {'Model':<6} {'Lead':>4} {'N':>4} "
          f"{'RawMAE':>7} {'V1bMAE':>7} {'V1bBias':>8} "
          f"{'V1b-raw':>9}")
    print("-" * 75)
    for variable in ("high_f", "low_f"):
        for st in sorted(per_station.keys()):
            for model in ("hrrr", "nbm"):
                for lead in (0, 1):
                    r = per_station[st].get(variable, {}).get(
                        f"{model}_lead_{lead}")
                    if not r:
                        continue
                    print(f"{variable:<7} {st:<8} {model:<6} {lead:>4} "
                          f"{r['n']:>4} {r['raw_mae']:>7.3f} "
                          f"{r['v1b_mae']:>7.3f} "
                          f"{r['v1b_bias']:>+8.3f} "
                          f"{-r['improvement']:>+9.3f}")
        print()


if __name__ == "__main__":
    run()

"""
conditional_bias_temperature.py — do atmospheric predictors at
issuance improve HRRR TEMPERATURE bias correction?

Directive priority #1: "Determine whether forecast atmospheric
conditions explain systematic numerical weather model errors."

PR #31 showed CAPE/PWAT/dewpoint predict PRECIPITATION error. The
question now: do these same predictors improve TEMPERATURE bias
correction beyond unconditional mean bias?

Procedure (walk-forward, per station, at replica archive stations):
  1. For each (station, target_date) at lead 0:
      - HRRR daily high and low temperature (from archive TMP_2m)
      - Observed high/low (from backtest observations)
      - Forecast-time atmospheric features (from atmospheric_predictors)
  2. Standardize features on expanding training window.
  3. Ridge regression: signed_bias ~ intercept + coefs * features.
  4. V1b_uncond: training mean bias only.
  5. V4d_condbias: predicted bias from ridge.
  6. Score raw / V1b / V4d on same matched sample via walk-forward.

Variables: high and low (daily extrema from HRRR TMP_2m hourly).

Features: cape_max, pwat_mean, wind_mean, dpt_mean (same as PR #31).

MIN_TRAIN_N = 25.
MIN_COND_N  = 40  (don't fit conditional model with too few training).

Expected: if V4d beats V1b (significantly), atmospheric regime affects
temperature bias and should be used operationally. If null — the
unconditional bias is sufficient.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_atmo_predictors import (
    _daily_atmo_stats, _ridge_fit, _standardize, FEATURE_NAMES,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "conditional_bias_temp_summary.json"
ROWS_LOG     = ROOT / "backtest" / "conditional_bias_temp_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")
KELVIN_TO_F = lambda k: (k - 273.15) * 9 / 5 + 32  # noqa

MIN_TRAIN_N = 25
MIN_COND_N  = 40


def _daily_tmp_from_hrrr(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    {(station, init_iso): {local_day: {high_f, low_f, n_hours}}}
    """
    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"temps": []}))
    for r in records:
        if r.get("variable") != "TMP_2m":
            continue
        init_dt = datetime.fromisoformat(r["init_datetime"])
        valid_utc = init_dt + timedelta(hours=r["fxx"])
        local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        out[(r["station_id"], r["init_datetime"])][local_day]["temps"].append(
            KELVIN_TO_F(r["value"]))

    result: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for key, by_day in out.items():
        for day, bucket in by_day.items():
            temps = bucket["temps"]
            if len(temps) < 12:
                continue
            result[key][day] = {
                "high_f": round(max(temps), 2),
                "low_f":  round(min(temps), 2),
                "n_hours": len(temps),
            }
    return result


def _apply_ridge(coefs: list[float], standardized_x: list[float]) -> float:
    if not coefs:
        return 0.0
    return coefs[0] + sum(c * xi for c, xi in zip(coefs[1:], standardized_x))


def _run_variable(variable: str, archive: list[dict], tmp_daily: dict,
                   atmo: dict, obs: dict) -> tuple[list[dict], dict]:
    """
    Run walk-forward evaluation for one temperature variable
    ('high_f' or 'low_f'). Returns (all_rows, per_station_summary).
    """
    rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        # Build chronological list
        chrono = []
        for (st, init_iso), by_day in tmp_daily.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            bucket = by_day.get(init_local)
            if not bucket:
                continue
            atmo_rec = atmo.get((station, init_iso), {}).get(init_local)
            if not atmo_rec:
                continue
            features = [atmo_rec.get(f) for f in FEATURE_NAMES]
            if None in features:
                continue
            obs_rec = obs.get(station, {}).get(init_local)
            if not obs_rec:
                continue
            obs_var = "high" if variable == "high_f" else "low"
            if obs_rec.get(obs_var) is None:
                continue
            chrono.append({
                "target_date": init_local,
                "forecast": bucket[variable],
                "observed": obs_rec[obs_var],
                "features": features,
            })
        chrono.sort(key=lambda r: r["target_date"])
        if len(chrono) < MIN_COND_N + 10:
            continue

        # Walk-forward
        raw_errs, v1b_errs, v4d_errs = [], [], []
        for i, r in enumerate(chrono):
            if i < MIN_TRAIN_N:
                continue

            train = chrono[:i]
            train_biases = [t["forecast"] - t["observed"] for t in train]
            mean_bias = mean(train_biases)

            # V1b
            v1b_pred = r["forecast"] - mean_bias
            # V4d conditional
            if i >= MIN_COND_N:
                train_X = [t["features"] for t in train]
                X_std, means_f, stds_f = _standardize(train_X)
                coefs = _ridge_fit(X_std, train_biases, l2=0.5)
                x_today_std = [
                    (r["features"][j] - means_f[j]) / stds_f[j]
                    for j in range(len(means_f))
                ]
                pred_bias = _apply_ridge(coefs, x_today_std)
                v4d_pred = r["forecast"] - pred_bias
            else:
                v4d_pred = v1b_pred

            raw_err = r["forecast"] - r["observed"]
            v1b_err = v1b_pred - r["observed"]
            v4d_err = v4d_pred - r["observed"]
            raw_errs.append(raw_err)
            v1b_errs.append(v1b_err)
            v4d_errs.append(v4d_err)

            rows.append({
                "station": station,
                "variable": variable,
                "target_date": r["target_date"],
                "n_train": i,
                "forecast": r["forecast"],
                "observed": r["observed"],
                "raw_err": round(raw_err, 2),
                "v1b_err": round(v1b_err, 2),
                "v4d_err": round(v4d_err, 2),
            })

        if len(raw_errs) < 10:
            continue
        per_station[station] = {
            "variable":  variable,
            "n":         len(raw_errs),
            "raw_mae":   round(mean(abs(e) for e in raw_errs), 3),
            "v1b_mae":   round(mean(abs(e) for e in v1b_errs), 3),
            "v4d_mae":   round(mean(abs(e) for e in v4d_errs), 3),
            "raw_bias":  round(mean(raw_errs), 3),
            "v1b_bias":  round(mean(v1b_errs), 3),
            "v4d_bias":  round(mean(v4d_errs), 3),
            "v4d_vs_v1b_mae": round(mean(abs(e) for e in v4d_errs)
                                      - mean(abs(e) for e in v1b_errs), 3),
        }
    return rows, per_station


def run():
    archive = load_archive("hrrr")
    tmp_daily = _daily_tmp_from_hrrr(archive)
    atmo = _daily_atmo_stats(archive)
    obs = load_observations()

    all_rows = []
    per_var_per_station: dict = {}

    for variable in ("high_f", "low_f"):
        rows, per_st = _run_variable(variable, archive, tmp_daily, atmo, obs)
        all_rows.extend(rows)
        per_var_per_station[variable] = per_st

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "variables": sorted(per_var_per_station.keys()),
        "per_variable_station": per_var_per_station,
    }, indent=2))

    # Print
    print("\n=== Conditional bias correction for HRRR TEMPERATURE ===\n")
    print(f"{'Station':<8} {'Var':<7} {'N':>4} {'RawMAE':>7} {'V1bMAE':>7} "
          f"{'V4dMAE':>7}  {'Δv4d_v1b':>9}  Verdict")
    print("-" * 70)
    for variable in ("high_f", "low_f"):
        for st in sorted(per_var_per_station[variable].keys()):
            r = per_var_per_station[variable][st]
            delta = r["v4d_vs_v1b_mae"]
            verdict = ("**better**" if delta < -0.02 else
                       ("worse" if delta > 0.02 else "tied"))
            print(f"{st:<8} {variable:<7} {r['n']:>4} "
                  f"{r['raw_mae']:>7.3f} {r['v1b_mae']:>7.3f} "
                  f"{r['v4d_mae']:>7.3f}  {delta:>+9.3f}  {verdict}")
        print()


if __name__ == "__main__":
    run()

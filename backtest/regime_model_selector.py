"""
regime_model_selector.py — predict which model (HRRR/GFS/GEFS_mean)
will have the smallest absolute error on precipitation amount today,
using forecast-time atmospheric predictors.

Directive #3: storm-specific model selection. If atmospheric regime
at forecast issuance predicts which model wins, we have a usable
operational selector.

Hypothesis: convective-friendly regimes (high CAPE) favour HRRR;
stratiform regimes favour GEFS; moist-but-stable regimes favour GFS.

Procedure (walk-forward, per station):
  1. For each (station, target_date), label the "best model" as
     argmin(|forecast - observed|) across {hrrr, gfs, gefs_mean}.
  2. From chrono[:i] training, fit a simple 3-class classifier: for
     each candidate model, learn a linear-on-standardized-features
     score. At test time, pick the model with the highest score.
  3. Score the selector's forecast (= chosen model's forecast) against
     observed. Compare to always-GEFS, always-HRRR, equal-blend.

Honest baseline: always-GEFS (the operational default per earlier
findings). Beating always-GEFS is the bar.

Features: cape_max, pwat_max_mm, wind_max, dpt_mean, temp_mean_f.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_atmo_predictors import _ridge_fit, _standardize
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.storm_type import _hrrr_daily_atmo_stats

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "regime_selector_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

MODELS = ("hrrr", "gfs", "gefs_mean")
MIN_TRAIN_N = 25
# storm_type._hrrr_daily_atmo_stats doesn't compute dpt_mean —
# drop it. (precip_atmo_predictors._daily_atmo_stats does, but it
# returns values keyed differently. Keep this driver on the storm_type
# features only to avoid cross-module key-schema fragility.)
FEATURES = ("cape_max", "pwat_max_mm", "wind_max", "temp_mean_f")


def _lead_zero(daily: dict, station: str) -> dict[str, float]:
    out = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 4)
    return out


def _apply_ridge(coefs: list[float], standardized_x: list[float]) -> float:
    if not coefs:
        return 0.0
    return coefs[0] + sum(c * xi for c, xi in zip(coefs[1:], standardized_x))


def run():
    archive = load_archive("hrrr")
    atmo_stats = _hrrr_daily_atmo_stats(archive)
    atmo_by_station_day = defaultdict(dict)
    for (station, init_iso), by_day in atmo_stats.items():
        for day, rec in by_day.items():
            if day not in atmo_by_station_day[station]:
                atmo_by_station_day[station][day] = rec

    daily = {m: daily_apcp_in_per_model(
        [r for r in load_archive(m) if r.get("variable") == "APCP_srf"], m)
             for m in MODELS}
    obs = load_observations()

    per_station = {}

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        fx = {m: _lead_zero(daily[m], station) for m in MODELS}
        atmo = atmo_by_station_day.get(station, {})

        common = sorted(
            set.intersection(*(set(fx[m].keys()) for m in MODELS))
            & set(atmo.keys())
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(common) < MIN_TRAIN_N + 10:
            continue

        # Build chrono rows
        rows = []
        for d in common:
            features = [atmo[d].get(f) for f in FEATURES]
            if None in features:
                continue
            o = station_obs[d]["precip_in"]
            model_fx = {m: fx[m][d] for m in MODELS}
            best_model = min(MODELS, key=lambda m: abs(model_fx[m] - o))
            rows.append({
                "date": d, "features": features,
                "model_fx": model_fx,
                "observed": o,
                "best_model": best_model,
            })
        if len(rows) < MIN_TRAIN_N + 10:
            continue

        # Walk-forward classifier.
        # Train on WET days only (observed > 0.01") — the selector's
        # usefulness is predicated on model differences, which are
        # ~zero on dry days where all models correctly predict zero.
        # Including dry days makes the classifier learn tie-breaking
        # noise and collapse to always-HRRR.
        selector_fx = []
        selector_label = []
        gefs_fx_test = []
        hrrr_fx_test = []
        blend_fx_test = []
        observed_test = []
        n_eval = 0

        for i, r in enumerate(rows):
            if i < MIN_TRAIN_N:
                continue
            train_wet = [t for t in rows[:i] if t["observed"] > 0.01]
            if len(train_wet) < 10:
                # Not enough wet days yet to train a meaningful classifier;
                # fall back to always-GEFS (operational baseline from PR #47)
                chosen = "gefs_mean"
            else:
                X_train = [t["features"] for t in train_wet]
                X_std, means_f, stds_f = _standardize(X_train)

                scores = {}
                for m in MODELS:
                    y = [1.0 if t["best_model"] == m else 0.0 for t in train_wet]
                    coefs = _ridge_fit(X_std, y, l2=0.5)
                    x_std = [(r["features"][j] - means_f[j]) / stds_f[j]
                              for j in range(len(means_f))]
                    scores[m] = _apply_ridge(coefs, x_std)
                chosen = max(scores, key=scores.get)
            selector_fx.append(r["model_fx"][chosen])
            selector_label.append(chosen)
            gefs_fx_test.append(r["model_fx"]["gefs_mean"])
            hrrr_fx_test.append(r["model_fx"]["hrrr"])
            blend_fx_test.append(mean(r["model_fx"][m] for m in MODELS))
            observed_test.append(r["observed"])
            n_eval += 1

        if n_eval < 10:
            continue

        def _mae(preds):
            return sum(abs(p - o) for p, o in zip(preds, observed_test)) / len(preds)

        # How often did selector match best_model?
        best_in_test = [rows[i]["best_model"] for i in range(MIN_TRAIN_N, len(rows))]
        selector_hits = sum(1 for sl, bl in zip(selector_label, best_in_test)
                              if sl == bl)
        selector_acc = selector_hits / len(selector_label)
        random_acc = 1 / 3.0
        gefs_always_hits = sum(1 for bl in best_in_test if bl == "gefs_mean")
        gefs_always_acc  = gefs_always_hits / len(best_in_test)

        per_station[station] = {
            "n_eval":        n_eval,
            "selector_mae":  round(_mae(selector_fx), 4),
            "gefs_mae":      round(_mae(gefs_fx_test), 4),
            "hrrr_mae":      round(_mae(hrrr_fx_test), 4),
            "equal_blend_mae": round(_mae(blend_fx_test), 4),
            "selector_hit_rate":      round(selector_acc, 3),
            "random_hit_rate":        round(random_acc, 3),
            "always_gefs_hit_rate":   round(gefs_always_acc, 3),
            "selector_chose": {
                "hrrr": sum(1 for s in selector_label if s == "hrrr"),
                "gfs":  sum(1 for s in selector_label if s == "gfs"),
                "gefs_mean": sum(1 for s in selector_label if s == "gefs_mean"),
            },
        }

    SUMMARY_PATH.write_text(json.dumps({
        "features":    list(FEATURES),
        "min_train_n": MIN_TRAIN_N,
        "stations":    sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Atmospheric-predictor model selector (walk-forward) ===\n")
    print(f"Features: {', '.join(FEATURES)}\n")
    print(f"{'Station':<8} {'N':>4} {'SelMAE':>7} {'GEFSMAE':>8} {'HRRR MAE':>9} "
          f"{'Blend MAE':>10} {'Sel_hit':>8} {'Always_GEFS':>11}  {'Sel choices':<30}")
    print("-" * 105)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        cho = r["selector_chose"]
        cho_s = f"h={cho['hrrr']} g={cho['gfs']} e={cho['gefs_mean']}"
        print(f"{st:<8} {r['n_eval']:>4} {r['selector_mae']:>7.4f} "
              f"{r['gefs_mae']:>8.4f} {r['hrrr_mae']:>9.4f} "
              f"{r['equal_blend_mae']:>10.4f} "
              f"{r['selector_hit_rate']:>8.2f} "
              f"{r['always_gefs_hit_rate']:>11.2f}   {cho_s:<30}")

    print(f"\nRandom hit rate baseline: 0.33")
    print("A selector that beats both random AND always-GEFS hit rate while "
          "producing lower MAE than GEFS alone is a WIN.")


if __name__ == "__main__":
    run()

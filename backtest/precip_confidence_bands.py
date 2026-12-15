"""
precip_confidence_bands.py — regime-dependent confidence bands on top
of raw HRRR precipitation forecasts.

Rationale: V4b attempted to USE atmospheric regime signal to CORRECT
HRRR's mean bias. That failed (raw HRRR is near-unbiased already; a
mean-shift converted dry days to wet forecasts). But the same atmo-
spheric signal legitimately explains forecast-error VARIANCE — PWAT
and CAPE at forecast-time correlate with |error|, so an "expected
error magnitude" per day is tractable.

Procedure (walk-forward, per station):
  1. Collect training days 0..i-1 with features (PWAT, CAPE, dewpoint)
     at forecast-time AND observed |error|.
  2. Fit ridge regression: |err| ~ intercept + features (standardized).
  3. Predict |err_hat| for today's feature vector → central uncertainty.
  4. Compute standard deviation of residuals from training and use
     mu_hat ± sigma as the ~68% confidence band, mu_hat ± 2*sigma as
     ~95% band.

Report:
  - Per-station: fraction of actual observed |err| within the 68% / 95%
    bands (calibration check; should be ~0.68, ~0.95 under normality).
  - Per-row: forecast_in, expected_abs_err, band_68_width, band_95_width,
    actual_abs_err, hit_68, hit_95.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import daily_apcp_in, MIN_COVERAGE_HOURS
from backtest.precip_atmo_predictors import (
    _daily_atmo_stats, _ridge_fit, _standardize, FEATURE_NAMES,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "precip_confidence_summary.json"
ROWS_LOG     = ROOT / "backtest" / "precip_confidence_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 25


def _apply_ridge(coefs: list[float], standardized_x: list[float]) -> float:
    """Apply (intercept, c1, ..., cp) coefficients to a standardized x."""
    if not coefs:
        return 0.0
    return coefs[0] + sum(c * xi for c, xi in zip(coefs[1:], standardized_x))


def run():
    archive = load_archive("hrrr")
    atmo = _daily_atmo_stats(archive)
    daily = daily_apcp_in([r for r in archive if r.get("variable") == "APCP_srf"])
    obs = load_observations()

    all_rows: list[dict] = []
    per_station: dict = {}

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        chrono: list[dict] = []
        for (st, init_iso), by_day in daily.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            bucket = by_day.get(init_local)
            if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            o_rec = station_obs.get(init_local)
            if not o_rec or o_rec.get("precip_in") is None:
                continue
            atmo_rec = atmo.get((station, init_iso), {}).get(init_local)
            if not atmo_rec:
                continue
            features = [atmo_rec.get(f) for f in FEATURE_NAMES]
            if None in features:
                continue
            chrono.append({
                "target_date": init_local,
                "forecast_in": bucket["accum_in"],
                "observed_in": o_rec["precip_in"],
                "features":    features,
            })
        chrono.sort(key=lambda r: r["target_date"])
        if len(chrono) < MIN_TRAIN_N + 10:
            continue

        # Walk-forward band fitting
        rows: list[dict] = []
        hit_68 = 0
        hit_95 = 0
        n_eval = 0
        for i, r in enumerate(chrono):
            if i < MIN_TRAIN_N:
                continue
            train = chrono[:i]
            train_X = [t["features"] for t in train]
            train_y = [abs(t["forecast_in"] - t["observed_in"]) for t in train]
            X_std, means, stds = _standardize(train_X)
            coefs = _ridge_fit(X_std, train_y, l2=0.5)
            # Predict training residual SD
            train_preds = [_apply_ridge(coefs, row) for row in X_std]
            residuals = [y - p for y, p in zip(train_y, train_preds)]
            resid_sd = stdev(residuals) if len(residuals) > 1 else 0.0

            # Standardize today's features using training mean+sd
            x_today_std = [
                (r["features"][j] - means[j]) / stds[j]
                for j in range(len(means))
            ]
            expected_err = max(0.0, _apply_ridge(coefs, x_today_std))

            # Bands: central ± {1, 2} * residual SD, clipped to >= 0
            band_68_low  = max(0.0, expected_err - resid_sd)
            band_68_high = expected_err + resid_sd
            band_95_low  = max(0.0, expected_err - 2 * resid_sd)
            band_95_high = expected_err + 2 * resid_sd

            # Score
            actual_err = abs(r["forecast_in"] - r["observed_in"])
            in_68 = band_68_low <= actual_err <= band_68_high
            in_95 = band_95_low <= actual_err <= band_95_high
            hit_68 += int(in_68)
            hit_95 += int(in_95)
            n_eval += 1

            rows.append({
                "station":           station,
                "target_date":       r["target_date"],
                "n_train":           i,
                "forecast_in":       round(r["forecast_in"], 3),
                "observed_in":       r["observed_in"],
                "actual_abs_error":  round(actual_err, 4),
                "expected_abs_error": round(expected_err, 4),
                "residual_sd":        round(resid_sd, 4),
                "band_68": [round(band_68_low, 4), round(band_68_high, 4)],
                "band_95": [round(band_95_low, 4), round(band_95_high, 4)],
                "in_68": in_68, "in_95": in_95,
            })

        all_rows.extend(rows)
        if n_eval < 10:
            continue

        per_station[station] = {
            "n":           n_eval,
            "calibration_68":  round(hit_68 / n_eval, 3),  # should be ~0.68
            "calibration_95":  round(hit_95 / n_eval, 3),  # should be ~0.95
            "mean_actual_err":  round(mean(r["actual_abs_error"] for r in rows), 4),
            "mean_expected_err": round(mean(r["expected_abs_error"] for r in rows), 4),
            "mean_band_68_width": round(mean(
                r["band_68"][1] - r["band_68"][0] for r in rows), 4),
            "mean_band_95_width": round(mean(
                r["band_95"][1] - r["band_95"][0] for r in rows), 4),
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
        "note": "calibration_68 should be ~0.68 if bands are well-calibrated; "
                "calibration_95 should be ~0.95.",
    }, indent=2))

    print("\n=== Precipitation confidence bands (raw HRRR ± atmo-dependent width) ===\n")
    print(f"{'Station':<8} {'N':>4} {'ActualErr':>10} {'ExpErr':>8} "
          f"{'68%Width':>9} {'Cal68':>6} {'95%Width':>9} {'Cal95':>6}")
    print("-" * 80)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n']:>4} {r['mean_actual_err']:>10.4f} "
              f"{r['mean_expected_err']:>8.4f} "
              f"{r['mean_band_68_width']:>9.4f} {r['calibration_68']:>6.2f} "
              f"{r['mean_band_95_width']:>9.4f} {r['calibration_95']:>6.2f}")

    print("\nInterpretation:")
    print("  Cal68 should ~= 0.68 (fraction of actual errors inside ±1σ)")
    print("  Cal95 should ~= 0.95 (fraction of actual errors inside ±2σ)")
    print("  Values well below target = bands too narrow (over-confident)")
    print("  Values well above target = bands too wide (under-confident)")


if __name__ == "__main__":
    run()

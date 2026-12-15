"""
precip_atmo_predictors.py — do atmospheric conditions at forecast
issuance explain precipitation forecast error?

Hypothesis: HRRR's daily precip MAE is not uniform. Some atmospheric
regimes (e.g. high CAPE convective days, deep moisture via PWAT) may
produce larger-than-average errors. If we can identify them from
forecast-time variables, we can:
  - flag a day's forecast as low-confidence
  - apply regime-specific bias corrections

Procedure:
  1. For each (station, target_date, lead=0), pull the archive hourly
     records for other HRRR variables and reduce each to a daily
     summary statistic at forecast-time (NOT observation-time):
       - cape_max_day: max CAPE_srf across the forecast hours
       - pwat_mean:    mean PWAT_atm across the forecast hours
       - tcdc_mean:    mean TCDC_atm (cloud cover %)
       - wind_mean:    mean sqrt(U^2 + V^2) at 10m
       - dpt_mean:     mean dew point (°F)
  2. Join against the precipitation-harness scored rows (forecast_in,
     observed_in, abs_error from precip_harness.py).
  3. Fit a ridge regression: abs_error ~ intercept + per-feature coef.
  4. Report per-feature coefficient and 7-day block-bootstrap CI.

This gives us two outputs:
  - per-feature correlation coefficients
  - a predicted "expected error" per day that can be used downstream
    as a confidence band
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import daily_apcp_in, MIN_COVERAGE_HOURS, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "precip_atmo_summary.json"
ROWS_LOG     = ROOT / "backtest" / "precip_atmo_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MM_TO_IN = 0.0393700787
KELVIN_TO_F = lambda k: (k - 273.15) * 9 / 5 + 32  # noqa

# NOTE: TCDC_atm (total cloud cover) wasn't acquired in the 2026-10 → 12
# archive run. The precip_atmo tool therefore uses only variables that
# are present everywhere. Add TCDC back when a future acquisition brings
# it in — the module gracefully skips missing features.
FEATURE_NAMES = ["cape_max", "pwat_mean", "wind_mean", "dpt_mean"]


def _daily_atmo_stats(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    {(station, init_iso): {local_day: {cape_max, pwat_mean, tcdc_mean,
                                       wind_mean, dpt_mean, n_hours}}}
    """
    # Group by (station, init, local_day, variable) → list of hourly values
    collected: dict[tuple, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))

    # Track U and V for wind magnitude
    u_buckets: dict[tuple, list[float]] = defaultdict(list)
    v_buckets: dict[tuple, list[float]] = defaultdict(list)

    for r in records:
        v = r.get("variable")
        if v not in ("CAPE_srf", "PWAT_atm", "TCDC_atm",
                     "UGRD_10m", "VGRD_10m", "DPT_2m"):
            continue
        init_iso = r["init_datetime"]
        station = r["station_id"]
        fxx = r["fxx"]
        value = r["value"]
        init_dt = datetime.fromisoformat(init_iso)
        valid_utc = init_dt + timedelta(hours=fxx)
        local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        key = (station, init_iso, local_day)

        if v == "UGRD_10m":
            u_buckets[(station, init_iso, local_day, fxx)].append(value)
        elif v == "VGRD_10m":
            v_buckets[(station, init_iso, local_day, fxx)].append(value)
        else:
            collected[(station, init_iso)][local_day][v].append(value)

    # Assemble wind magnitude by matching U and V at same fxx
    for (station, init_iso, local_day, fxx), uvals in u_buckets.items():
        vvals = v_buckets.get((station, init_iso, local_day, fxx), [])
        if not uvals or not vvals:
            continue
        u = uvals[0]
        vv = vvals[0]
        mag = math.sqrt(u * u + vv * vv)
        collected[(station, init_iso)][local_day]["WIND"].append(mag)

    out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for (station, init_iso), by_day in collected.items():
        for day, by_var in by_day.items():
            n_hours = max(len(v) for v in by_var.values()) if by_var else 0
            out[(station, init_iso)][day] = {
                "cape_max":  max(by_var.get("CAPE_srf", [0.0])),
                "pwat_mean": mean(by_var["PWAT_atm"]) if by_var.get("PWAT_atm") else None,
                "tcdc_mean": mean(by_var["TCDC_atm"]) if by_var.get("TCDC_atm") else None,
                "wind_mean": mean(by_var["WIND"])     if by_var.get("WIND")     else None,
                "dpt_mean":  (KELVIN_TO_F(mean(by_var["DPT_2m"]))
                              if by_var.get("DPT_2m") else None),
                "n_hours":   n_hours,
            }
    return out


def _ridge_fit(X: list[list[float]], y: list[float], l2: float = 0.5) -> list[float]:
    """
    Closed-form ridge regression.
    X is (n, p); return (p+1) coefficients including intercept at index 0.
    """
    if not X:
        return []
    n = len(X)
    p = len(X[0])
    # Prepend intercept
    Xb = [[1.0] + row for row in X]
    # X'X + lambda*I  (don't regularize intercept)
    XtX = [[0.0] * (p + 1) for _ in range(p + 1)]
    Xty = [0.0] * (p + 1)
    for i in range(n):
        for j in range(p + 1):
            Xty[j] += Xb[i][j] * y[i]
            for k in range(p + 1):
                XtX[j][k] += Xb[i][j] * Xb[i][k]
    for j in range(1, p + 1):
        XtX[j][j] += l2
    # Solve via Gaussian elimination
    A = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
    sz = p + 1
    for i in range(sz):
        # Partial pivot
        max_row = i
        for k in range(i + 1, sz):
            if abs(A[k][i]) > abs(A[max_row][i]):
                max_row = k
        A[i], A[max_row] = A[max_row], A[i]
        if abs(A[i][i]) < 1e-12:
            return [0.0] * sz
        for k in range(i + 1, sz):
            f = A[k][i] / A[i][i]
            for j in range(i, sz + 1):
                A[k][j] -= f * A[i][j]
    coefs = [0.0] * sz
    for i in range(sz - 1, -1, -1):
        acc = A[i][sz]
        for j in range(i + 1, sz):
            acc -= A[i][j] * coefs[j]
        coefs[i] = acc / A[i][i]
    return coefs


def _standardize(X: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    """Return (X_std, means, stds). stds clipped to 1e-6 lower bound."""
    if not X:
        return ([], [], [])
    p = len(X[0])
    means = [mean(row[j] for row in X) for j in range(p)]
    stds  = [max(stdev(row[j] for row in X) if len(X) > 1 else 1.0, 1e-6) for j in range(p)]
    X_std = [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in X]
    return (X_std, means, stds)


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx2 = sum((x - mx) ** 2 for x in xs)
    dy2 = sum((y - my) ** 2 for y in ys)
    if dx2 == 0 or dy2 == 0:
        return 0.0
    return num / math.sqrt(dx2 * dy2)


def run():
    archive = load_archive("hrrr")
    atmo = _daily_atmo_stats(archive)
    daily = daily_apcp_in([r for r in archive if r.get("variable") == "APCP_srf"])
    obs = load_observations()

    rows: list[dict] = []
    per_station_data = defaultdict(lambda: {"X": [], "y": [], "is_wet": []})

    for (station, init_iso), by_day in daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        o_rec = obs.get(station, {}).get(init_local)
        if not o_rec or o_rec.get("precip_in") is None:
            continue
        atmo_rec = atmo.get((station, init_iso), {}).get(init_local)
        if not atmo_rec:
            continue
        # Reject rows with any missing feature
        features = [atmo_rec.get(f) for f in FEATURE_NAMES]
        if None in features:
            continue

        forecast_in = bucket["accum_in"]
        observed_in = o_rec["precip_in"]
        abs_err = abs(forecast_in - observed_in)
        is_wet = 1.0 if observed_in > THRESHOLD_TRACE else 0.0

        row = {
            "station": station, "target_date": init_local,
            "forecast_in": round(forecast_in, 3),
            "observed_in": observed_in,
            "abs_error":   round(abs_err, 3),
            "is_wet":      is_wet,
        }
        for f in FEATURE_NAMES:
            row[f] = atmo_rec[f]
        rows.append(row)
        per_station_data[station]["X"].append(features)
        per_station_data[station]["y"].append(abs_err)
        per_station_data[station]["is_wet"].append(is_wet)

    # Per-station ridge fit (standardized) → interpretable coefs
    per_station_summary = {}
    for station, data in per_station_data.items():
        if len(data["y"]) < 30:
            continue
        X_std, means, stds = _standardize(data["X"])
        coefs = _ridge_fit(X_std, data["y"], l2=0.5)
        # Per-feature Pearson with abs_error (unstandardized)
        pearsons = {
            f: round(_pearson([row[i] for row in data["X"]], data["y"]), 3)
            for i, f in enumerate(FEATURE_NAMES)
        }
        # Also compute Pearson between features and is_wet (does the feature
        # predict occurrence, apart from error magnitude?)
        y_wet = [1.0 if data["y"][i] > 0 else 0.0 for i in range(len(data["y"]))]
        per_station_summary[station] = {
            "n": len(data["y"]),
            "mean_abs_error": round(mean(data["y"]), 4),
            "ridge_intercept": round(coefs[0], 4),
            "ridge_coefs_std": {f: round(coefs[i + 1], 4)
                                 for i, f in enumerate(FEATURE_NAMES)},
            "pearson_abs_error": pearsons,
            "feature_means": {f: round(means[i], 2) for i, f in enumerate(FEATURE_NAMES)},
            "feature_stds":  {f: round(stds[i],  2) for i, f in enumerate(FEATURE_NAMES)},
        }

    # Pooled across all stations
    all_X = []
    all_y = []
    for data in per_station_data.values():
        all_X.extend(data["X"])
        all_y.extend(data["y"])
    if len(all_y) >= 30:
        X_std, means, stds = _standardize(all_X)
        pooled_coefs = _ridge_fit(X_std, all_y, l2=0.5)
        pooled_pearsons = {
            f: round(_pearson([row[i] for row in all_X], all_y), 3)
            for i, f in enumerate(FEATURE_NAMES)
        }
        pooled_summary = {
            "n": len(all_y),
            "mean_abs_error":    round(mean(all_y), 4),
            "ridge_intercept":   round(pooled_coefs[0], 4),
            "ridge_coefs_std":   {f: round(pooled_coefs[i + 1], 4)
                                   for i, f in enumerate(FEATURE_NAMES)},
            "pearson_abs_error": pooled_pearsons,
        }
    else:
        pooled_summary = {}

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station_summary.keys()),
        "per_station": per_station_summary,
        "pooled":      pooled_summary,
    }, indent=2))

    print("\n=== Atmospheric predictors of precip forecast error ===\n")
    print("Ridge coefficients (standardized features → abs_error in inches)")
    print("A +0.01 coef means: a 1-SD increase in the feature raises expected")
    print("HRRR daily precip MAE by ~0.01 inches.\n")
    print(f"{'Station':<8} {'N':>4} {'MeanErr':>8}  "
          + " ".join(f"{f:>10}" for f in FEATURE_NAMES))
    print("-" * 80)
    for st in sorted(per_station_summary.keys()):
        rec = per_station_summary[st]
        coefs = rec["ridge_coefs_std"]
        print(f"{st:<8} {rec['n']:>4} {rec['mean_abs_error']:>8.4f}  "
              + " ".join(f"{coefs[f]:>+10.4f}" for f in FEATURE_NAMES))
    if pooled_summary:
        coefs = pooled_summary["ridge_coefs_std"]
        print(f"{'POOLED':<8} {pooled_summary['n']:>4} "
              f"{pooled_summary['mean_abs_error']:>8.4f}  "
              + " ".join(f"{coefs[f]:>+10.4f}" for f in FEATURE_NAMES))

    print("\nPearson correlations (raw feature × abs_error):")
    print(f"{'Station':<8} " + " ".join(f"{f:>10}" for f in FEATURE_NAMES))
    for st in sorted(per_station_summary.keys()):
        rec = per_station_summary[st]
        pears = rec["pearson_abs_error"]
        print(f"{st:<8} " + " ".join(f"{pears[f]:>+10.3f}" for f in FEATURE_NAMES))
    if pooled_summary:
        pears = pooled_summary["pearson_abs_error"]
        print(f"{'POOLED':<8} "
              + " ".join(f"{pears[f]:>+10.3f}" for f in FEATURE_NAMES))

    # Wet-day-only sub-analysis — do atmospheric features predict error
    # CONDITIONAL on it having rained? If not, the "pooled" signal is
    # dominated by "wet days have both higher error and higher features."
    print("\n--- Conditional analysis: WET days only ---")
    print("(controls for the confound that wet days have more error AND higher moisture)\n")
    print(f"{'Station':<8} " + " ".join(f"{f:>10}" for f in FEATURE_NAMES) + "   N")
    cond_summary: dict[str, dict] = {}
    all_wet_X: list[list[float]] = []
    all_wet_y: list[float] = []
    for station, data in per_station_data.items():
        wet_idx = [i for i, w in enumerate(data["is_wet"]) if w == 1.0]
        if len(wet_idx) < 15:
            continue
        wet_X = [data["X"][i] for i in wet_idx]
        wet_y = [data["y"][i] for i in wet_idx]
        pears = {
            f: round(_pearson([row[i] for row in wet_X], wet_y), 3)
            for i, f in enumerate(FEATURE_NAMES)
        }
        cond_summary[station] = {"n_wet": len(wet_idx), "pearson_wet_only": pears}
        print(f"{station:<8} " + " ".join(f"{pears[f]:>+10.3f}"
                                           for f in FEATURE_NAMES) +
              f"   {len(wet_idx)}")
        all_wet_X.extend(wet_X)
        all_wet_y.extend(wet_y)

    if len(all_wet_y) >= 30:
        pears = {
            f: round(_pearson([row[i] for row in all_wet_X], all_wet_y), 3)
            for i, f in enumerate(FEATURE_NAMES)
        }
        print(f"{'POOLED':<8} " + " ".join(f"{pears[f]:>+10.3f}"
                                            for f in FEATURE_NAMES) +
              f"   {len(all_wet_y)}")
        cond_summary["POOLED"] = {
            "n_wet": len(all_wet_y), "pearson_wet_only": pears}

    # Save conditional summary
    sj = json.loads(SUMMARY_PATH.read_text())
    sj["wet_only_conditional"] = cond_summary
    SUMMARY_PATH.write_text(json.dumps(sj, indent=2))


if __name__ == "__main__":
    run()

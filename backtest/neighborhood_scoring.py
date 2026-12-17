"""
neighborhood_scoring.py — score the neighborhood pilot data against
the point-nearest baseline using the shared verification framework.

Directive #2: evaluate whether neighborhood information improves
point-specific forecasts. Specifically distinguishes:
  - probability of precipitation at the STATION LOCATION
  - probability of precipitation ANYWHERE in the neighborhood

Reads backtest/neighborhood_pilot_results.jsonl (from the
neighborhood-pilot workflow runs), constructs MatchedSamples per
(station, init, radius), and runs calendar-day block bootstrap on
the MAE differences:

  nearest_in     vs observed       — point-specific baseline
  mean_in        vs observed       — neighborhood mean
  max_in         vs observed       — neighborhood maximum (hard OR)
  p_above_0_10   as Brier@0.10     — neighborhood exceedance probability

Per radius × threshold, report:
  - Bootstrap CI on each variant vs nearest_in
  - Honest caveat: nearest_in may be the point-specific BEST
    estimator for point-truth, while mean/max are better for
    "did storm hit near here" — those are different questions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample, verify_integrity, calendar_day_block_bootstrap,
    mae_of, brier_at,
)

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "backtest" / "neighborhood_pilot_results.jsonl"
OUT = ROOT / "backtest" / "neighborhood_scoring_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

RADII_KM = (15, 30, 50, 100)
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)


def _load_pilot_rows() -> list[dict]:
    if not PILOT.exists():
        return []
    rows = []
    for line in PILOT.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _build_matched_samples() -> dict[int, list[MatchedSample]]:
    """Returns {radius_km: [MatchedSample, ...]}. One sample per
    (station, init, radius)."""
    rows = _load_pilot_rows()
    by_radius: dict[int, list[MatchedSample]] = defaultdict(list)
    for r in rows:
        try:
            init_utc = datetime.fromisoformat(r["init_utc"])
            day_start_local = (init_utc.astimezone(ET)
                                .replace(hour=0, minute=0, second=0))
            day_start_utc = day_start_local.astimezone(timezone.utc)
            day_end_utc = day_start_utc + timedelta(days=1)
            samples = by_radius[int(r["radius_km"])]
            samples.append(MatchedSample(
                issuance_utc=    init_utc,
                station=         r["station"],
                target_date=     r["target_date"],
                valid_start_utc= day_start_utc,
                valid_end_utc=   day_end_utc,
                forecast_lead_h= (day_end_utc - init_utc).total_seconds() / 3600,
                source_inits=    {"hrrr": init_utc},
                predictions={
                    "nearest":    float(r.get("nearest_in") or 0.0),
                    "mean":       float(r.get("mean_in") or 0.0),
                    "max":        float(r.get("max_in") or 0.0),
                    "p_above_0_10": float(r.get("p_above_0_10") or 0.0),
                    "p_above_0_25": float(r.get("p_above_0_25") or 0.0),
                    "p_above_0_50": float(r.get("p_above_0_50") or 0.0),
                    "p_above_1_00": float(r.get("p_above_1_00") or 0.0),
                },
                observed=        float(r["observed_in"]),
                partition=       partition_of_month(r["target_date"][:7]),
                hourly_complete= True,
                meta={"n_cells": r.get("n_cells")},
            ))
        except (KeyError, TypeError, ValueError):
            continue
    return by_radius


def run():
    by_radius = _build_matched_samples()
    report: dict = {"radii": {}}
    print(f"[neigh_score] radii loaded: {sorted(by_radius.keys())}")

    for R in sorted(by_radius.keys()):
        samples = by_radius[R]
        integrity = verify_integrity(samples)
        print(f"\n== R={R}km, n={len(samples)}, "
              f"integrity_ok={integrity['ok']} "
              f"issues={len(integrity['issues'])} ==")
        # MAE comparisons: mean / max / nearest, all paired
        boot_mean_vs_nearest = calendar_day_block_bootstrap(
            samples, mae_of("mean"), mae_of("nearest"),
            block_days=1, n_boot=1000, seed=20261216,
            group_by="target_date",
        )
        boot_max_vs_nearest = calendar_day_block_bootstrap(
            samples, mae_of("max"), mae_of("nearest"),
            block_days=1, n_boot=1000, seed=20261216,
            group_by="target_date",
        )
        print(f"   MAE  nearest={mae_of('nearest')(samples):.4f}  "
              f"mean={mae_of('mean')(samples):.4f}  "
              f"max={mae_of('max')(samples):.4f}")
        print(f"     mean vs nearest : Δ={boot_mean_vs_nearest['point_diff']:+.4f}  "
              f"95% CI [{boot_mean_vs_nearest['ci_lo']:+.4f}, {boot_mean_vs_nearest['ci_hi']:+.4f}]  "
              f"excl 0: {'YES' if boot_mean_vs_nearest.get('ci_excludes_zero') else 'no'}  "
              f"n_days={boot_mean_vs_nearest.get('n_days','n/a')}")
        print(f"      max vs nearest : Δ={boot_max_vs_nearest['point_diff']:+.4f}  "
              f"95% CI [{boot_max_vs_nearest['ci_lo']:+.4f}, {boot_max_vs_nearest['ci_hi']:+.4f}]  "
              f"excl 0: {'YES' if boot_max_vs_nearest.get('ci_excludes_zero') else 'no'}  "
              f"n_days={boot_max_vs_nearest.get('n_days','n/a')}")

        # Brier for neighborhood exceedance probability vs point indicator
        # at each threshold. Note: this scores the probability of
        # "precip somewhere within R" against point gauge truth —
        # expected to be MISCALIBRATED upwards (positive bias).
        thr_results: dict = {}
        for T in THRESHOLDS:
            tkey = f"p_above_{T:.2f}".replace(".", "_")
            # Point indicator (binary):
            point_ind = brier_at(T, "nearest")
            neighborhood_prob = brier_at(T, tkey)
            boot = calendar_day_block_bootstrap(
                samples, neighborhood_prob, point_ind,
                block_days=1, n_boot=1000, seed=20261216,
            )
            thr_results[str(T)] = {
                "n_rows":        len(samples),
                "brier_neighborhood_prob":  round(neighborhood_prob(samples), 5),
                "brier_point_indicator":    round(point_ind(samples), 5),
                "bootstrap_neigh_vs_point": boot,
            }
            excl = "YES" if boot.get("ci_excludes_zero") else "no"
            print(f"     T=≥{T}  Brier_pt_ind={thr_results[str(T)]['brier_point_indicator']:.4f}  "
                  f"Brier_neigh_P={thr_results[str(T)]['brier_neighborhood_prob']:.4f}  "
                  f"Δ={boot['point_diff']:+.4f}  "
                  f"CI [{boot['ci_lo']:+.4f}, {boot['ci_hi']:+.4f}]  "
                  f"excl 0: {excl}")

        report["radii"][str(R)] = {
            "n": len(samples),
            "integrity": integrity,
            "mae": {
                "nearest": mae_of("nearest")(samples),
                "mean":    mae_of("mean")(samples),
                "max":     mae_of("max")(samples),
            },
            "bootstrap_mean_vs_nearest": boot_mean_vs_nearest,
            "bootstrap_max_vs_nearest":  boot_max_vs_nearest,
            "thresholds":                thr_results,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\n[neigh_score] wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    run()

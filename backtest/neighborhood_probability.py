"""
neighborhood_probability.py — spatial neighborhood precipitation
probabilities (directive #3, new research direction).

For each matched (station, issuance), extract every HRRR grid cell
within `radius_km` of the station and compute:
  P_neigh(≥T) = (# neighborhood cells with 24h accum ≥ T) / n_neigh

Compared to the point-specific indicator I(point_HRRR ≥ T), this
spatial probability asks: "did ANY grid cell within R km of the
station exceed T?"

Verification compares:
  - I(point ≥ T)              : conventional point forecast
  - P_neigh(≥T; R)            : neighborhood probability
  - mean_neigh ≥ T            : spatial mean exceeds T
  - max_neigh ≥ T             : any cell exceeds T (hard OR)

Multiple radii are swept: 15, 30, 50, 100 km. Larger R should
pick up storm-displacement value (the storm came CLOSE but missed
the station).

**NO new acquisition in this PR** — extracts the neighborhood from
the ALREADY-ACQUIRED HRRR point rows by re-fetching the same bytes
and widening the extraction window. This requires live GRIB re-read
from NOAA Open Data, so the driver is wrapped as a dispatchable
workflow; the point-only archive is unchanged.

A PILOT MODE processes 1 station × N days to validate the method
before a full run.

Uses the shared scientific_verification framework for matched
samples, integrity checks, and calendar-day bootstrap.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample, verify_integrity, calendar_day_block_bootstrap, brier_at,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "neighborhood_probability_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

RADII_KM = (15, 30, 50, 100)
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
STATIONS = ["CMH", "DAY", "IND", "SPI"]
STATION_LATLON = {
    "CMH": (39.99, -82.89),
    "DAY": (39.90, -84.22),
    "IND": (39.72, -86.29),
    "SPI": (39.84, -89.68),
    "FTCY": (39.95, -84.94),
}


def _load_iem_hourly(sid: str) -> dict[datetime, float]:
    p = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly" / f"{sid}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("valid_utc")
        pi = r.get("precip_in")
        if v and pi is not None:
            try:
                out[datetime.fromisoformat(v)] = float(pi)
            except ValueError:
                pass
    return out


def _accumulate_gauge(obs: dict, start: datetime, end: datetime) -> tuple[float | None, int, int]:
    t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    expected = 0
    have = 0
    total = 0.0
    while t <= end:
        expected += 1
        if t in obs:
            have += 1
            total += obs[t]
        t += timedelta(hours=1)
    if expected == 0 or have < expected:
        return None, have, expected
    return round(total, 4), have, expected


def _neighborhood_24h_accum_in(station: str, init_utc: datetime,
                                  radius_km: int) -> tuple[list[float], dict] | None:
    """Fetch every HRRR grid cell within radius_km and integrate APCP
    fxx=1..24 cumulatively-since-init to a daily total per cell.
    Returns (per_cell_24h_in, meta) or None if the HRRR cycle isn't
    reachable."""
    from backtest.archive_fetch import fetch_neighborhood_values, MODELS
    # HRRR fxx 24 is the final hour (fxx=24 = cumulative to 24h). Fxx 0 = 0.
    # Per-cell 24h = fxx=24 value minus fxx=0 value. In practice HRRR
    # provides APCP as "since-init" so we only need fxx=24.
    MM_TO_IN = 0.0393700787
    run_date = init_utc.strftime("%Y-%m-%d")
    cycle = init_utc.hour
    lat, lon = STATION_LATLON[station]
    try:
        res = fetch_neighborhood_values(
            model="hrrr", run_date=run_date, cycle=cycle, fxx=24,
            var="APCP", level="surface",
            lat=lat, lon=lon, radius_km=radius_km,
        )
    except Exception as e:
        return None
    # Values are in kg/m^2 == mm; convert to in
    cells_in = [round(p["value"] * MM_TO_IN, 4) for p in res["points"]]
    meta = {
        "n_cells":  res["n_points"],
        "radius_km": radius_km,
        "distances_km": [round(p["distance_km"], 2) for p in res["points"]],
    }
    return cells_in, meta


def pilot(station: str = "CMH", n_days: int = 5):
    """Prove the method on a handful of days before full acquisition."""
    obs = _load_iem_hourly(station)
    if not obs:
        print(f"[pilot] no IEM gauge for {station}")
        return
    # Pick a handful of 06Z HRRR cycles from Oct-Nov 2026 (DEV window)
    base_date = datetime(2026, 10, 15, 6, 0, tzinfo=timezone.utc)
    inits = [base_date + timedelta(days=i) for i in range(n_days)]
    results = []
    for init_utc in inits:
        day_start_local = (init_utc.astimezone(ET)
                            .replace(hour=0, minute=0, second=0))
        day_start_utc = day_start_local.astimezone(timezone.utc)
        day_end_utc = day_start_utc + timedelta(days=1)
        obs_sum, have, expected = _accumulate_gauge(obs, day_start_utc, day_end_utc)
        print(f"\n== {init_utc.isoformat()} == obs={obs_sum} "
              f"({have}/{expected} hours)")
        for R in RADII_KM:
            cells, meta = _neighborhood_24h_accum_in(station, init_utc, R) or (None, None)
            if cells is None:
                print(f"  R={R}km: FETCH ERROR")
                continue
            print(f"  R={R:3}km: n_cells={len(cells)}, "
                  f"mean={round(mean(cells), 4)}, "
                  f"max={round(max(cells), 4)}, "
                  f"p_above_0.10={round(sum(1 for v in cells if v >= 0.10)/len(cells), 3)}")
            results.append({
                "station":     station,
                "init_utc":    init_utc.isoformat(),
                "radius_km":   R,
                "n_cells":     len(cells),
                "obs_in":      obs_sum,
                "mean_in":     round(mean(cells), 4),
                "max_in":      round(max(cells), 4),
                "p_above_0_10": round(sum(1 for v in cells if v >= 0.10) / len(cells), 3),
                "cells_sample": cells[:5],
            })
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true",
                    help="fetch 5 DEV days for 1 station to validate the method")
    ap.add_argument("--station", default="CMH")
    ap.add_argument("--n-days", type=int, default=5)
    args = ap.parse_args()
    if args.pilot:
        pilot(station=args.station, n_days=args.n_days)
    else:
        print("[neighborhood_probability] run with --pilot first")

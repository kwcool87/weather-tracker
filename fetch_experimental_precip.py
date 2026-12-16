"""
fetch_experimental_precip.py — issue genuinely prospective precipitation
forecasts across standard horizons (next 1/3/6/12h, remaining_today,
overnight, tomorrow, day_plus_2..10).

Replaces target-day issuance (which produced 0% truly prospective
records per audit PR #87). New architecture:
  1. Determine horizons relative to issuance_utc
  2. For each horizon, find the latest cycle per model that covers
     the valid_end. Models may use DIFFERENT cycles if valid_period
     alignment is preserved.
  3. Acquire the needed cycle data if not already in the backtest
     archive.
  4. Extract per-hour precip and accumulate over the valid_period.
  5. Append to the immutable archive with full provenance.

Writes:
  data/prospective_forecasts.jsonl  — the new immutable archive
  data/experimental_runs.jsonl      — per-run manifest
"""

from __future__ import annotations

import json
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"
MANIFEST_PATH = ROOT / "data" / "experimental_runs.jsonl"


def _acquire_missing_cycles(cycles_needed: dict[str, set], now_utc: datetime) -> dict:
    """Trigger acquisition for any cycle not already in the archive.
    cycles_needed: {model: {cycle_iso, ...}}
    Returns {status, details}.
    """
    from backtest.acquire import run as acquire_run
    from backtest.archive_loader import load_archive

    attempts = []
    for model, iso_set in cycles_needed.items():
        for cycle_iso in iso_set:
            cycle_dt = datetime.fromisoformat(cycle_iso)
            # Check if any records exist locally
            existing = [r for r in load_archive(model)
                         if r.get("init_datetime") == cycle_iso
                         and r.get("variable") == "APCP_srf"]
            if existing:
                attempts.append({"model": model, "cycle": cycle_iso,
                                   "status": "already_local"})
                continue
            # Need to fetch
            try:
                acquire_run(
                    start=cycle_dt.strftime("%Y-%m-%d"),
                    end=cycle_dt.strftime("%Y-%m-%d"),
                    models=[model],
                    cycles=[cycle_dt.hour],
                    variables=["APCP_srf"],
                    max_fxx={"hrrr": 48, "gfs": 72, "nbm": 48, "gefs_mean": 240},
                )
                attempts.append({"model": model, "cycle": cycle_iso,
                                   "status": "fetched"})
            except Exception as e:
                attempts.append({"model": model, "cycle": cycle_iso,
                                   "status": "error", "error": str(e)[:200]})
    return {"attempts": attempts}


def main():
    from prospective_forecasts import (
        issue_prospective_forecasts, define_horizons, latest_cycle_covering,
        BLEND_MODELS,
    )
    from backtest.stations import backtest_stations

    now_utc = datetime.now(timezone.utc)
    start_iso = now_utc.isoformat()
    print(f"[prospective] start {start_iso}")

    # Pre-compute all cycles we'll need across all horizons
    cycles_needed: dict[str, set] = {m: set() for m in BLEND_MODELS}
    for h in define_horizons(now_utc):
        for m in BLEND_MODELS:
            cycle = latest_cycle_covering(m, h.valid_end, now_utc)
            if cycle is not None:
                cycles_needed[m].add(cycle.isoformat())

    # Acquire any missing cycles
    acq = _acquire_missing_cycles(cycles_needed, now_utc)
    print(f"[prospective] acquired/checked {len(acq['attempts'])} model-cycles")

    # Issue forecasts
    stations = [s["id"] for s in backtest_stations()]
    records = issue_prospective_forecasts(now_utc, stations)

    # Append all records (never overwrite)
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing_keys = set()
    if ARCHIVE_PATH.exists():
        for line in ARCHIVE_PATH.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                # Dedup by (issuance_utc, station_id, horizon_name, variant_id)
                key = (r.get("issuance_utc"), r.get("station_id"),
                        r.get("horizon_name"), r.get("variant_id"))
                existing_keys.add(key)
            except json.JSONDecodeError:
                continue

    n_appended = 0
    n_complete = 0
    n_incomplete = 0
    with open(ARCHIVE_PATH, "a") as fp:
        for r in records:
            key = (r["issuance_utc"], r["station_id"],
                    r["horizon_name"], r["variant_id"])
            if key in existing_keys:
                continue
            fp.write(json.dumps(r) + "\n")
            n_appended += 1
            if r.get("status") == "complete":
                n_complete += 1
            else:
                n_incomplete += 1

    print(f"[prospective] appended {n_appended} records "
          f"({n_complete} complete, {n_incomplete} incomplete)")
    manifest_path = ROOT / "data" / "experimental_runs.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a") as fp:
        fp.write(json.dumps({
            "issuance_utc":     start_iso,
            "appended":         n_appended,
            "n_complete":       n_complete,
            "n_incomplete":     n_incomplete,
            "acquisition":      acq,
            "architecture":     "prospective_v2",
        }) + "\n")


if __name__ == "__main__":
    main()

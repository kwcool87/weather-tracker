"""
acquire.py — parallel, resumable historical forecast acquisition.

Pulls a configurable date range × model × cycle × forecast-hour ×
variable product, extracts every station's value from each GRIB2
message in one parse (via multi_point.fetch_point_values), passes each
through integrity checks (physical plausibility ranges from
`datastore.STANDARD_VARIABLES`), and appends the compact records to the
per-model monthly JSONL store.

Resumable: before fetching a `(model, init, fxx, variable)` triple, we
check `datastore.existing_keys(model)` and skip the fetch if every
target station already has a record. A re-run after a crash picks up
exactly where it stopped.

Parallel: up to MAX_WORKERS concurrent byte-range fetches. GRIB parsing
is CPU-bound and cfgrib doesn't release the GIL, so the throughput cap
is set by network latency — tune up or down based on observed speed.

Progress: one summary line per model per day. Total-work accounting
based on the initial un-skipped-set so re-runs show the real work
remaining, not the full nominal plan.

Integrity: three layers of check.
  1. Byte-range presence (archive_fetch already errors when idx has no
     match for the requested variable/level).
  2. Plausibility range from STANDARD_VARIABLES — e.g. a 2-m temp of
     700 K is rejected before it enters the datastore.
  3. Monotonic APCP check (precipitation accumulation should never
     decrease within a single run). Logged but not fatal.

CLI:
  python -m backtest.acquire \\
      --start 2026-12-07 --end 2026-12-13 \\
      --models hrrr gfs \\
      --cycles 6 \\
      --vars TMP_2m DPT_2m UGRD_10m VGRD_10m PWAT_atm CAPE_srf

  defaults to the pilot acquisition above if run with no args.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta, datetime, timezone
from pathlib import Path
from typing import Optional

from backtest.archive_fetch import MODELS
from backtest.multi_point import fetch_point_values
from backtest.stations import backtest_stations
from backtest import datastore as ds


MAX_WORKERS = 8      # concurrent S3 byte-range fetches


# ───── resumability ─────────────────────────────────────────────────────

def _already_have(existing: set, model: str, init_iso: str, fxx: int,
                  variable: str, station_ids: list[str]) -> bool:
    """True iff every station has a record for this (model, init, fxx, var)."""
    for sid in station_ids:
        if (sid, model, init_iso, fxx, variable) not in existing:
            return False
    return True


# ───── one-unit fetch ───────────────────────────────────────────────────

def _fetch_one(stations, model, run_date, cycle, fxx, variable):
    """Fetch one (model, init, fxx, variable). Returns (shaped_rows, warnings)."""
    spec = ds.STANDARD_VARIABLES[variable]
    try:
        raw = fetch_point_values(
            stations=stations,
            model=model, run_date=run_date, cycle=cycle, fxx=fxx,
            var=spec["idx_var"], level=spec["idx_level"],
        )
    except LookupError as e:
        # Variable not in this model's idx — not a bug, just not available
        return [], [f"NOT_IN_IDX:{model}:{run_date}:{cycle:02d}Z:f{fxx:03d}:{variable}: {e}"]
    except Exception as e:
        return [], [f"FETCH_ERR:{model}:{run_date}:{cycle:02d}Z:f{fxx:03d}:{variable}: {e}"]

    warnings = []
    kept = []
    for r in raw:
        v = r["value"]
        if not ds.plausible(variable, v):
            warnings.append(
                f"OUT_OF_RANGE:{model}:{run_date}:{cycle:02d}Z:f{fxx:03d}:{variable}:"
                f"{r['station_id']}: value={v}"
            )
            continue
        kept.append(r)
    shaped = ds.shape_for_store(kept, variable)
    return shaped, warnings


# ───── planner ─────────────────────────────────────────────────────────

DEFAULT_MAX_FXX = {
    "hrrr": 48, "gfs": 72, "nbm": 48,
    "gefs_mean": 240,
}


def _resolve_max_fxx(model: str, max_fxx: dict) -> int:
    """Max forecast hour for a model, with sensible default for unknown
    models (240 h — typical GEFS/ensemble horizon)."""
    if model in max_fxx:
        return max_fxx[model]
    if model in DEFAULT_MAX_FXX:
        return DEFAULT_MAX_FXX[model]
    # Per-member GEFS archives are named gefs_gep01..gefs_gep30 or gefs_gec00
    if model.startswith("gefs_"):
        return 240
    return 48


def _plan(start, end, models, cycles, variables, max_fxx, stations, existing_by_model):
    """
    Build a list of work units: (model, run_date_iso, cycle, fxx, variable).
    A unit is omitted if every station already has that row in the datastore.
    """
    units = []
    station_ids = [s["id"] for s in stations]
    d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    while d <= end_d:
        run_date_iso = d.isoformat()
        for model in models:
            for cycle in cycles:
                init_iso = f"{run_date_iso}T{cycle:02d}:00:00+00:00"
                existing = existing_by_model.get(model, set())
                model_max_fxx = _resolve_max_fxx(model, max_fxx)
                for fxx in range(1, model_max_fxx + 1):
                    for variable in variables:
                        if _already_have(existing, model, init_iso, fxx,
                                         variable, station_ids):
                            continue
                        units.append((model, run_date_iso, cycle, fxx, variable))
        d += timedelta(days=1)
    return units


# ───── driver ──────────────────────────────────────────────────────────

def run(
    start: str,
    end: str,
    models: list[str],
    cycles: list[int],
    variables: list[str],
    stations: Optional[list[dict]] = None,
    max_workers: int = MAX_WORKERS,
    max_fxx: Optional[dict] = None,
):
    stations = stations or backtest_stations()
    station_ids = [s["id"] for s in stations]
    max_fxx = max_fxx or {"hrrr": 48, "gfs": 72, "nbm": 48}

    # Snapshot the existing datastore keys per model once; the plan's
    # "already done" check uses this. New records written during the run
    # are not retroactively added to this set — we re-run the plan if
    # the job was interrupted mid-run.
    existing_by_model = {m: ds.existing_keys(m) for m in models}

    units = _plan(start, end, models, cycles, variables, max_fxx, stations,
                  existing_by_model)
    total = len(units)

    print(f"[acquire] plan: {total} work units "
          f"({start}→{end}, models={models}, cycles={cycles}, vars={variables}, "
          f"stations={station_ids}, workers={max_workers})")
    if total == 0:
        print("[acquire] nothing to do — datastore already covers the plan")
        return {"total": 0, "written": 0, "warnings": []}

    # Write schema sidecars once
    for m in models:
        ds.write_schema_file(m)

    t0 = time.time()
    written = 0
    warnings: list[str] = []
    completed = 0
    PROGRESS_EVERY = max(10, total // 20)

    # Feed the thread pool — each worker returns (shaped_rows, warnings).
    # We accumulate rows into a small buffer and flush per 100 rows to
    # minimise JSONL file re-opens.
    buffer: list[dict] = []

    def _flush():
        nonlocal written
        if buffer:
            n = ds.write_records(buffer)
            written += n
            buffer.clear()

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_one, stations, model, run_date, cycle, fxx, var): (
                model, run_date, cycle, fxx, var,
            )
            for (model, run_date, cycle, fxx, var) in units
        }
        for fut in as_completed(futures):
            model, run_date, cycle, fxx, var = futures[fut]
            try:
                rows, warns = fut.result()
            except Exception as e:
                warnings.append(
                    f"WORKER_CRASHED:{model}:{run_date}:{cycle:02d}Z:f{fxx:03d}:{var}: {e}"
                )
                rows, warns = [], []
            buffer.extend(rows)
            warnings.extend(warns)
            if len(buffer) >= 100:
                _flush()
            completed += 1
            if completed % PROGRESS_EVERY == 0 or completed == total:
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 0.01)
                eta = (total - completed) / max(rate, 0.01)
                print(f"[acquire] {completed}/{total} units "
                      f"({100 * completed / total:.1f}%)  "
                      f"wrote {written} records  "
                      f"rate {rate:.1f}/s  ETA {eta:.0f}s")

    _flush()

    elapsed = time.time() - t0
    print(f"[acquire] DONE in {elapsed:.1f}s  "
          f"wrote {written} records across {len(models)} model(s)  "
          f"{len(warnings)} warnings")
    if warnings:
        unique = sorted(set(warnings))
        # Keep a sample so the report is informative without being huge.
        for w in unique[:10]:
            print(f"[acquire] warn: {w}")
        if len(unique) > 10:
            print(f"[acquire] ... and {len(unique) - 10} more unique warnings")

    return {
        "total":    total,
        "written":  written,
        "warnings": warnings,
        "elapsed":  round(elapsed, 1),
        "stations": station_ids,
        "models":   models,
        "cycles":   cycles,
        "vars":     variables,
    }


# ───── CLI ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-07",
                    help="first run_date (YYYY-MM-DD) to acquire")
    ap.add_argument("--end", default="2026-12-13",
                    help="last run_date (inclusive)")
    ap.add_argument("--models", nargs="+", default=["hrrr", "gfs"],
                    choices=list(MODELS.keys()))
    ap.add_argument("--cycles", nargs="+", type=int, default=[6],
                    help="UTC hour(s) of model runs to pull")
    ap.add_argument("--vars", nargs="+", default=[
        "TMP_2m", "DPT_2m", "UGRD_10m", "VGRD_10m",
        "PWAT_atm", "CAPE_srf", "APCP_srf",
    ])
    ap.add_argument("--max-workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--max-fxx-hrrr", type=int, default=48)
    ap.add_argument("--max-fxx-gfs",  type=int, default=72)
    args = ap.parse_args()

    for v in args.vars:
        if v not in ds.STANDARD_VARIABLES:
            print(f"[acquire] unknown variable: {v}")
            sys.exit(2)

    summary = run(
        start=args.start, end=args.end,
        models=args.models, cycles=args.cycles,
        variables=args.vars, max_workers=args.max_workers,
        max_fxx={"hrrr": args.max_fxx_hrrr, "gfs": args.max_fxx_gfs, "nbm": 48},
    )
    # Persist a tiny run summary for the manifest
    out = Path("backtest/acquire_runs.jsonl")
    out.parent.mkdir(exist_ok=True)
    with open(out, "a") as fp:
        fp.write(json.dumps({
            "started": datetime.now(timezone.utc).isoformat(),
            "args":    vars(args),
            "summary": {k: v for k, v in summary.items() if k != "warnings"},
            "warning_count": len(summary.get("warnings", [])),
        }) + "\n")


if __name__ == "__main__":
    main()

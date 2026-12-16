"""
experimental_precip.py — issue experimental independent precipitation
forecasts for today, appending to the immutable archive.

Directive: begin issuing and archiving the currently available
experimental independent precipitation forecasts through the existing
weather tracker. Deterministic equal-weight blend, GEFS mean and
two-stage methodology where live inputs are available.

Design principles (from the directive):
  - Immutable issuance records: every forecast is appended to a
    JSONL archive; prior forecasts are NEVER overwritten.
  - Clearly labeled as experimental.
  - Separate INDEPENDENT family from ENHANCED (NWS/NBM inputs).
  - BAM strictly excluded.
  - Each record carries: issuance timestamp, target period, source
    initialization times, algorithm version, forecast values.

This module fetches the most recent available HRRR, GFS, and GEFS
mean precipitation forecasts via the backtest/archive_fetch pipeline
(NOAA Open Data on AWS), computes:
  - independent_equal_blend:  mean(HRRR, GFS, GEFS_mean)  (deterministic)
  - independent_gefs_mean:    GEFS mean only (recommended per earlier
                              results)
  - independent_ensemble_min / max: envelope from the 3-model
                              mini-ensemble

And writes one record per combination (station, target_date, variant)
to data/experimental_precip_archive.jsonl.

This is a scaffold: live-cycle recency handling is simplified to
"use the most-recent 06Z cycle that exists in the archive." A
production variant would walk back to the newest archive cycle.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.stations import backtest_stations

ROOT = Path(__file__).resolve().parent
ARCHIVE_PATH = ROOT / "data" / "experimental_precip_archive.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

# Algorithm identifiers (never change meaning after they are archived)
INDEPENDENT_SOURCES = ("hrrr", "gfs", "gefs_mean")

ALGORITHM_VERSIONS = {
    "independent_equal_blend": "equal_mean_HGE_v1",
    "independent_gefs_mean":   "gefs_mean_v1",
    "independent_ensemble":    "three_model_minmax_v1",
}


def _lead_zero_rows(daily: dict, station: str) -> dict[str, dict]:
    """{target_date: {accum_in, init_iso, n_hours}} where target == init_local_day."""
    out = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        if init_local not in out or init_iso > out[init_local]["init_iso"]:
            out[init_local] = {
                "accum_in": round(bucket["accum_in"], 4),
                "init_iso": init_iso,
                "n_hours":  bucket["n_hours"],
            }
    return out


def issue_experimental_forecasts(target_date: str = None) -> list[dict]:
    """
    Return the forecast records that WOULD be issued for target_date
    (format YYYY-MM-DD). If None, uses the most recent target_date
    for which all three models have lead-0 data.

    Caller appends these records to ARCHIVE_PATH via
    append_experimental_forecasts().
    """
    now_utc = datetime.now(timezone.utc)
    issuance_iso = now_utc.isoformat()

    daily = {m: daily_apcp_in_per_model(
        [r for r in load_archive(m) if r.get("variable") == "APCP_srf"], m)
             for m in INDEPENDENT_SOURCES}

    records: list[dict] = []
    stations = [s["id"] for s in backtest_stations()]

    for station in stations:
        fx = {m: _lead_zero_rows(daily[m], station) for m in INDEPENDENT_SOURCES}
        # Candidate target dates: intersection of all three
        common = sorted(set.intersection(*(set(fx[m].keys()) for m in INDEPENDENT_SOURCES)))
        if not common:
            continue

        if target_date is None:
            # Default: most-recent target date with all three sources
            use_target = common[-1]
        else:
            if target_date not in common:
                continue
            use_target = target_date

        per_model = {m: fx[m][use_target] for m in INDEPENDENT_SOURCES}

        # Compute variants
        model_vals = [per_model[m]["accum_in"] for m in INDEPENDENT_SOURCES]
        equal_blend = round(mean(model_vals), 4)
        gefs_mean_only = per_model["gefs_mean"]["accum_in"]
        ens_min = round(min(model_vals), 4)
        ens_max = round(max(model_vals), 4)

        # Common header for all records
        base = {
            "issuance_utc":   issuance_iso,
            "station_id":     station,
            "target_date":    use_target,
            "lead_days":      0,
            "experimental":   True,
            "source_inits":   {m: per_model[m]["init_iso"] for m in INDEPENDENT_SOURCES},
            "source_values":  {m: per_model[m]["accum_in"] for m in INDEPENDENT_SOURCES},
            "family":         "independent",
        }

        records.append({**base,
            "variant_id":        "independent_equal_blend",
            "algorithm_version": ALGORITHM_VERSIONS["independent_equal_blend"],
            "forecast_in":       equal_blend,
        })
        records.append({**base,
            "variant_id":        "independent_gefs_mean",
            "algorithm_version": ALGORITHM_VERSIONS["independent_gefs_mean"],
            "forecast_in":       gefs_mean_only,
        })
        records.append({**base,
            "variant_id":        "independent_ensemble_range",
            "algorithm_version": ALGORITHM_VERSIONS["independent_ensemble"],
            "forecast_in":       equal_blend,
            "forecast_min_in":   ens_min,
            "forecast_max_in":   ens_max,
        })

    return records


def append_experimental_forecasts(records: list[dict]) -> int:
    """
    Append records to ARCHIVE_PATH. Returns number appended.
    Never overwrites; a (station, target_date, variant_id,
    source_inits) tuple already present is skipped to make the call
    idempotent across workflow retries. A different source_inits
    (= different init cycle) produces a new row — operational
    behaviour, since re-running with newer data yields a new forecast.
    """
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)

    existing_keys = set()
    if ARCHIVE_PATH.exists():
        for line in ARCHIVE_PATH.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                key = (r.get("station_id"), r.get("target_date"),
                        r.get("variant_id"),
                        json.dumps(r.get("source_inits"), sort_keys=True))
                existing_keys.add(key)
            except json.JSONDecodeError:
                continue

    n_appended = 0
    with open(ARCHIVE_PATH, "a") as fp:
        for r in records:
            k = (r.get("station_id"), r.get("target_date"),
                  r.get("variant_id"),
                  json.dumps(r.get("source_inits"), sort_keys=True))
            if k in existing_keys:
                continue
            fp.write(json.dumps(r) + "\n")
            n_appended += 1
    return n_appended


def run():
    records = issue_experimental_forecasts()
    n = append_experimental_forecasts(records)
    print(f"Issued {len(records)} experimental records; "
          f"appended {n} new rows to {ARCHIVE_PATH.name}")
    if records:
        print(f"  Example target_date: {records[0]['target_date']}, "
              f"issuance: {records[0]['issuance_utc']}")


if __name__ == "__main__":
    run()

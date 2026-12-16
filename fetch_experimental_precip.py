"""
fetch_experimental_precip.py — daily experimental independent
precipitation forecast issuance.

Target-day-first selection: issue forecasts for a specific weather-day
(local-ET), then pick each model's cycle that fully covers that day.

The natural operational target is "yesterday ET" (always has complete
cycles available) or "today ET" if morning cycles are already available.

For target local-ET day D, each model's natural cycle is the one whose
init time is early-morning on D UTC (so fxx 1-24 covers hours 2..26
UTC on D = roughly hours 21..20 ET, i.e. ~22 of 24 ET hours on D).
That cycle is at UTC 06Z for most reasonable choices — HRRR, GFS, GEFS
all publish a 06Z cycle.

Since cycles at UTC > 23 (really 00Z next day) require today's publication
lag, we walk the target day backward until we find one where all three
models' 06Z (or latest-available) cycles are ready.

Priority #2 compliance (directive): records include init times,
acquisition time, issuance time, cycle age, and a per-run manifest
captures attempts even when issuance fails.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/Indiana/Indianapolis")

# Per-model publication lag (hours after cycle time)
PUBLICATION_LAG = {"hrrr": 1.0, "gfs": 4.0, "gefs_mean": 7.0}
# Target cycle hour (UTC) for lead-0 coverage of the target local-ET day.
# UTC 06Z init = 02 AM ET → fxx 1-24 covers 03Z..26Z UTC = 22h ET on same day
TARGET_CYCLE_UTC_HOUR = 6
STALE_AGE_HOURS = 48


def _target_day_candidates(now_utc: datetime, max_candidates: int = 4) -> list[datetime]:
    """Return candidate target LOCAL-ET days to issue for, most recent first.

    Start with TODAY ET; walk back one day at a time. For each candidate
    target day, we need ALL three models to have their 06Z UTC cycle
    published (06Z of that UTC day → 02 AM ET → lead-0 covers that day ET).
    """
    today_et = now_utc.astimezone(ET).date()
    return [datetime.combine(today_et - timedelta(days=i), datetime.min.time()).replace(
                tzinfo=ET)
            for i in range(max_candidates)]


def _cycle_for_target(model: str, target_local_day: datetime) -> datetime:
    """The canonical cycle datetime (UTC) for a given target local-ET day.

    Target ET day D → 06Z UTC on D (02 AM ET) → fxx 1-24 covers 03Z-26Z UTC
    = 22 hours of D ET + 2 hours of D+1 ET. That gives the ≥20-hour
    coverage required by MIN_COVERAGE_HOURS.
    """
    utc_day = target_local_day.astimezone(timezone.utc).date()
    return datetime(utc_day.year, utc_day.month, utc_day.day,
                     TARGET_CYCLE_UTC_HOUR, 0, 0, tzinfo=timezone.utc)


def _is_cycle_published(model: str, cycle_dt: datetime, now_utc: datetime) -> bool:
    age = (now_utc - cycle_dt).total_seconds() / 3600
    return age >= PUBLICATION_LAG[model] and age <= STALE_AGE_HOURS


def _try_fetch_cycle(model: str, cycle_dt: datetime) -> dict:
    """Fetch one specific cycle. Also fetch a couple of adjacent days
    so downstream init_local → target_day resolution works."""
    from backtest.acquire import run
    try:
        start_date = (cycle_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        end_date   = cycle_dt.strftime("%Y-%m-%d")
        summary = run(
            start=start_date, end=end_date,
            models=[model],
            cycles=[cycle_dt.hour],
            variables=["APCP_srf"],
            max_fxx={"hrrr": 24, "gfs": 24, "nbm": 24, "gefs_mean": 24},
        )
        return {"status": "ok", "summary": summary}
    except Exception as e:
        err_s = str(e)
        if "NoSuchKey" in err_s or "404" in err_s:
            return {"status": "missing", "error": err_s[:200]}
        return {"status": "error", "error": err_s[:200]}


def find_viable_target_day(now_utc: datetime) -> dict:
    """Walk back through candidate target days; for each, verify all
    three models have a published 06Z cycle. Fetch each cycle. Return
    the first viable target with per-model cycle info."""
    attempts = []
    for target in _target_day_candidates(now_utc):
        target_iso = target.date().isoformat()
        model_info = {}
        all_ok = True
        for model in ("hrrr", "gfs", "gefs_mean"):
            cycle = _cycle_for_target(model, target)
            published = _is_cycle_published(model, cycle, now_utc)
            age = (now_utc - cycle).total_seconds() / 3600
            if not published:
                model_info[model] = {
                    "cycle_iso": cycle.isoformat(),
                    "age_hours": round(age, 1),
                    "status": "not_yet_published" if age < PUBLICATION_LAG[model] else "stale",
                }
                all_ok = False
                continue
            result = _try_fetch_cycle(model, cycle)
            model_info[model] = {
                "cycle_iso": cycle.isoformat(),
                "age_hours": round(age, 1),
                "status": result["status"],
            }
            if result["status"] != "ok":
                all_ok = False
        attempts.append({"target_day_et": target_iso, "models": model_info})
        if all_ok:
            return {"target_day_et": target_iso,
                    "model_info": model_info,
                    "attempts": attempts}
    return {"target_day_et": None, "attempts": attempts}


def main():
    now_utc = datetime.now(timezone.utc)
    acquisition_start = now_utc.isoformat()
    print(f"[exp-precip] start {acquisition_start}")

    result = find_viable_target_day(now_utc)

    if result["target_day_et"] is None:
        print(f"[exp-precip] NO VIABLE TARGET found. "
              f"Attempts: {len(result['attempts'])} days.")
        manifest_path = ROOT / "data" / "experimental_runs.jsonl"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "a") as fp:
            fp.write(json.dumps({
                "acquisition_start": acquisition_start,
                "result": "no_viable_target",
                "attempts": result["attempts"],
            }) + "\n")
        sys.exit(0)

    target_day = result["target_day_et"]
    print(f"[exp-precip] target ET day: {target_day}")
    for model, info in result["model_info"].items():
        print(f"[exp-precip]   {model}: cycle {info['cycle_iso']} "
              f"(age {info['age_hours']}h)")

    issue_start = datetime.now(timezone.utc).isoformat()
    from experimental_precip import (
        issue_experimental_forecasts, append_experimental_forecasts, ARCHIVE_PATH)

    records = issue_experimental_forecasts(target_date=target_day)
    for r in records:
        r["acquisition_time_utc"] = acquisition_start
        r["cycle_ages_hours"] = {
            m: info["age_hours"]
            for m, info in result["model_info"].items()
        }
    n_appended = append_experimental_forecasts(records)
    print(f"[exp-precip] issued {len(records)} records; appended {n_appended}; "
          f"archive at {ARCHIVE_PATH}")

    manifest_path = ROOT / "data" / "experimental_runs.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a") as fp:
        fp.write(json.dumps({
            "acquisition_start": acquisition_start,
            "issue_start":       issue_start,
            "target_day_et":     target_day,
            "model_info":        result["model_info"],
            "records_issued":    len(records),
            "appended":          n_appended,
        }) + "\n")


if __name__ == "__main__":
    main()

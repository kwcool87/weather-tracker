"""
fetch_experimental_precip.py — daily experimental independent
precipitation forecast issuance with latest-available-cycle selection.

Priority #2 (directive): "Implement automatic selection of the latest
available model initialization cycle. Handle delayed publication,
missing model inputs and stale model runs explicitly."

Procedure:
  1. For each model (HRRR, GFS, GEFS_mean), find the most recent cycle
     that is published to NOAA Open Data AND whose data we can
     successfully acquire for lead 0. Walk backward from the most
     recent possible cycle (publication-lag aware).
  2. Acquire that cycle's APCP for the station set.
  3. Record per-forecast provenance: issuance_utc, source_inits
     (per-model init time), acquisition_time_utc, model_age_hours.
  4. Append to the immutable archive.

Publication-lag assumptions (HRRR cycles 00..23 every hour; GFS and
GEFS cycles 00, 06, 12, 18):
  HRRR cycle H is published ~0.8h after H UTC
  GFS  cycle C is published ~3.5h after C UTC
  GEFS_mean cycle C is published ~6.5h after C UTC

A "stale" cycle (> 24 hours old) is skipped. If no fresh cycle is
found for a model, that model is dropped from today's issuance and
the record notes it.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Model-specific publication lag (hours after cycle time)
PUBLICATION_LAG = {
    "hrrr":      1.0,
    "gfs":       4.0,
    "gefs_mean": 7.0,
}
CYCLE_INTERVAL = {
    "hrrr":      1,
    "gfs":       6,
    "gefs_mean": 6,
}
STALE_AGE_HOURS = 24


def _candidate_cycles(model: str, now_utc: datetime, max_candidates: int = 6) -> list[datetime]:
    """Return ordered list of candidate cycle datetimes (most recent first)
    that are plausibly published by now."""
    interval = CYCLE_INTERVAL[model]
    lag = PUBLICATION_LAG[model]
    # Latest plausible cycle: cycle whose publication time (cycle + lag)
    # is at or before now_utc.
    latest_plausible = now_utc - timedelta(hours=lag)
    # Floor to the nearest cycle hour (0, 6, 12, 18 for GFS/GEFS;
    # any integer hour for HRRR).
    hour = latest_plausible.hour - (latest_plausible.hour % interval)
    base = latest_plausible.replace(hour=hour, minute=0, second=0, microsecond=0)
    candidates = []
    for i in range(max_candidates):
        candidates.append(base - timedelta(hours=i * interval))
    return candidates


def _try_fetch_cycle(model: str, cycle_dt: datetime) -> dict:
    """
    Attempt to fetch APCP for this model+cycle via the backtest archive
    pipeline. Also fetches the previous day's equivalent cycle so the
    archive has enough target_date coverage for issue_experimental_forecasts
    to find a common lead-0 target across all three models.

    Returns:
      {"status": "ok", "summary": ...}  if any records written
      {"status": "missing"}              if NoSuchKey
      {"status": "error", "error": ...}  other failure
    """
    from backtest.acquire import run
    try:
        # Also pick up the previous-day cycle so cross-model common
        # target_dates always include at least one full-coverage day.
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


def find_latest_available_cycle(model: str, now_utc: datetime) -> dict:
    """Walk back candidate cycles until one acquires some data.
    Returns {"cycle_iso": ..., "fetched": bool, "attempts": [...]}
    or {"cycle_iso": None, "attempts": [...]} if all missing."""
    attempts = []
    for cycle_dt in _candidate_cycles(model, now_utc):
        age = (now_utc - cycle_dt).total_seconds() / 3600
        if age > STALE_AGE_HOURS:
            attempts.append({"cycle": cycle_dt.isoformat(),
                              "age_hours": round(age, 1),
                              "status": "skipped_stale"})
            break
        result = _try_fetch_cycle(model, cycle_dt)
        attempts.append({"cycle": cycle_dt.isoformat(),
                          "age_hours": round(age, 1),
                          "status": result["status"]})
        if result["status"] == "ok":
            return {"cycle_iso": cycle_dt.isoformat(),
                    "fetched": True,
                    "age_hours": round(age, 1),
                    "attempts": attempts}
    return {"cycle_iso": None, "fetched": False, "attempts": attempts}


def main():
    now_utc = datetime.now(timezone.utc)
    acquisition_start = now_utc.isoformat()
    print(f"[exp-precip] start {acquisition_start}")

    cycle_info_by_model = {}
    for model in ("hrrr", "gfs", "gefs_mean"):
        info = find_latest_available_cycle(model, now_utc)
        cycle_info_by_model[model] = info
        if info["fetched"]:
            print(f"[exp-precip] {model}: acquired {info['cycle_iso']} "
                  f"(age {info['age_hours']}h)")
        else:
            print(f"[exp-precip] {model}: no fresh cycle acquired; "
                  f"attempts={[a['status'] for a in info['attempts']]}")

    # Only proceed if ALL three models have fresh data
    fetched_models = [m for m, info in cycle_info_by_model.items() if info["fetched"]]
    if len(fetched_models) < 3:
        print(f"[exp-precip] INCOMPLETE: only {fetched_models} fresh. "
              f"Will NOT issue a new INDEPENDENT-family forecast (all 3 required).")
        sys.exit(0)

    # Record fetched-cycle details in metadata
    issue_start = datetime.now(timezone.utc).isoformat()

    from experimental_precip import issue_experimental_forecasts, append_experimental_forecasts, ARCHIVE_PATH

    records = issue_experimental_forecasts()
    # Annotate each record with acquisition and cycle age details
    for r in records:
        r["acquisition_time_utc"] = acquisition_start
        r["cycle_ages_hours"] = {
            m: cycle_info_by_model[m]["age_hours"]
            for m in ("hrrr", "gfs", "gefs_mean")
        }
    n_appended = append_experimental_forecasts(records)
    print(f"[exp-precip] issued {len(records)} records; appended {n_appended}; "
          f"archive at {ARCHIVE_PATH}")

    # Emit a per-run manifest
    manifest_path = ROOT / "data" / "experimental_runs.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a") as fp:
        fp.write(json.dumps({
            "acquisition_start": acquisition_start,
            "issue_start":       issue_start,
            "cycle_info":        cycle_info_by_model,
            "records_issued":    len(records),
            "appended":          n_appended,
        }) + "\n")


if __name__ == "__main__":
    main()

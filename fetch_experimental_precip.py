"""
fetch_experimental_precip.py — fetch today's HRRR, GFS, GEFS_mean
precipitation forecasts from NOAA Open Data for the current UTC day,
compute independent experimental forecast variants, and append to
the immutable archive.

This script is intended to run DAILY from the live weather-fetch
workflow after fetch_weather.py. It uses the same backtest/
archive_fetch infrastructure but writes the results both into the
backtest JSONL (so future verification can match them) AND the
experimental archive via experimental_precip.append_experimental_forecasts.

Scheduling:
  - Runs after fetch_weather.py (which runs 06-10 UTC)
  - By then, 06Z HRRR is available (~1h lag), 06Z GEFS mean available
    (~3h lag), 06Z GFS available (~3h lag). We target the 06Z cycle
    of TODAY.

Keeps the acquisition minimal: lead-0 only (fxx 1-24 for HRRR,
fxx 1-24 equivalent for GFS/GEFS).
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _fetch_today(cycle_hour: int = 6) -> dict:
    """Fetch today's HRRR, GFS, and GEFS mean APCP via archive_fetch."""
    from backtest.acquire import run
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print(f"[exp-precip] fetching {today} cycle {cycle_hour:02d}Z")
    try:
        summary = run(
            start=today, end=today,
            models=["hrrr", "gfs", "gefs_mean"],
            cycles=[cycle_hour],
            variables=["APCP_srf"],
            max_fxx={"hrrr": 24, "gfs": 24, "nbm": 24, "gefs_mean": 24},
        )
        return {"status": "ok", "summary": summary}
    except Exception as e:
        return {"status": "error", "error": str(e), "trace": traceback.format_exc()}


def _issue_and_append() -> dict:
    """Run issuance using the now-updated archive."""
    from experimental_precip import issue_experimental_forecasts, append_experimental_forecasts, ARCHIVE_PATH
    records = issue_experimental_forecasts()
    n_appended = append_experimental_forecasts(records)
    print(f"[exp-precip] issued {len(records)} records; appended {n_appended}; "
          f"archive at {ARCHIVE_PATH}")
    return {"records_issued": len(records), "appended": n_appended}


def main():
    t0 = time.time()
    fetch_result = _fetch_today(cycle_hour=6)
    print(json.dumps({"fetch": fetch_result}, indent=2, default=str))
    if fetch_result["status"] != "ok":
        print("[exp-precip] fetch failed; NOT issuing experimental forecasts.")
        sys.exit(0)  # Non-fatal — the daily workflow should still commit other data
    result = _issue_and_append()
    print(f"[exp-precip] DONE in {time.time() - t0:.1f}s")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

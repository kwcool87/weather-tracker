"""
pilot.py — end-to-end pilot: pull a historical HRRR / GFS run, aggregate
hourly 2-metre temperatures to a local-ET daily min/max, and compare to
the observed value.

Target: our point location, 39.9499 N / -84.9385 W. One run per model so
the pilot verifies the mechanics; scaling to multi-day/multi-model
coverage is the next iteration.

Outputs a dict with the archive-derived daily min/max, the observed
daily min/max from data/actuals.json, and the discrepancy. Written to
backtest/pilot_results.json and printed. Caches each byte-range slice
under backtest/cache/ so a re-run is a disk read.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.archive_fetch import fetch_point_value

ROOT = Path(__file__).resolve().parent.parent
ET = ZoneInfo("America/Indiana/Indianapolis")

LAT = 39.9499
LON = -84.9385


def _k_to_f(k: float) -> float:
    return k * 9.0 / 5.0 - 459.67


def hourly_temps_for_local_day(model: str, run_date: str, cycle: int,
                               target_local_date: str,
                               fxx_range: tuple[int, int],
                               var: str = "TMP",
                               level: str = "2 m above ground") -> list[dict]:
    """
    Fetch the variable at each forecast hour in fxx_range, keeping only
    hours whose valid time falls inside target_local_date (America/Indiana/
    Indianapolis).
    """
    out = []
    for fxx in range(fxx_range[0], fxx_range[1] + 1):
        try:
            rec = fetch_point_value(model, run_date, cycle, fxx, var, level, LAT, LON)
        except LookupError:
            # Some models skip hours (NBM) — just continue.
            continue
        valid_utc = datetime.fromisoformat(rec["valid_datetime"])
        if valid_utc.tzinfo is None:
            valid_utc = valid_utc.replace(tzinfo=timezone.utc)
        local_d = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        if local_d == target_local_date:
            rec["value_f"]   = round(_k_to_f(rec["value"]), 2)
            rec["local_day"] = local_d
            rec["local_hour"]= valid_utc.astimezone(ET).strftime("%H:%M")
            out.append(rec)
    return out


def daily_minmax(hourly: list[dict]) -> dict:
    if not hourly:
        return {"high": None, "low": None, "n_hours": 0}
    temps = [r["value_f"] for r in hourly]
    return {
        "high":    round(max(temps)),
        "low":     round(min(temps)),
        "n_hours": len(temps),
    }


def run_pilot(target_local_date: str = "2026-12-06",
              run_date: str = "2026-12-05",
              cycle: int = 12) -> dict:
    """
    HRRR 2026-12-05 12Z covers fxx 1-48, i.e. UTC 13 on Dec 5 through
    UTC 12 on Dec 7. In ET (UTC-5), that spans Dec 5 08:00 EST through
    Dec 7 07:00 EST. Any hour that lands inside the local day of the
    target is used.
    """
    results = {
        "target_local_date":    target_local_date,
        "run_date":             run_date,
        "cycle":                cycle,
        "lat":                  LAT,
        "lon":                  LON,
        "generated_at":         datetime.now(timezone.utc).isoformat(),
        "models":               {},
    }

    # HRRR: fxx 1-48 covers two days; cover all and filter by local date.
    t0 = time.time()
    hrrr_hourly = hourly_temps_for_local_day("hrrr", run_date, cycle,
                                             target_local_date, (1, 48))
    results["models"]["hrrr"] = {
        "daily":          daily_minmax(hrrr_hourly),
        "hours":          [{"valid": h["valid_datetime"],
                            "local_hour": h["local_hour"],
                            "value_f":    h["value_f"],
                            "grid":       [h["grid_lat"], h["grid_lon"]]}
                           for h in hrrr_hourly],
        "n_messages":     len(hrrr_hourly),
        "retrieval_seconds": round(time.time() - t0, 2),
    }

    # GFS: 3-hourly output in pgrb2.0p25. We use the 24-72 range to
    # capture target_local_date's local day. GFS forecast_hour steps for
    # f000-f120 are every 1 hour at first, 3-hourly later — but pgrb2.0p25
    # files exist at every hour we actually need.
    t0 = time.time()
    gfs_hourly = hourly_temps_for_local_day("gfs", run_date, cycle,
                                            target_local_date, (6, 72))
    results["models"]["gfs"] = {
        "daily":          daily_minmax(gfs_hourly),
        "n_messages":     len(gfs_hourly),
        "retrieval_seconds": round(time.time() - t0, 2),
    }

    # NBM: hourly through 36 h, 3-hourly after. CONUS file has every hour
    # we need for a next-day forecast.
    t0 = time.time()
    nbm_hourly = hourly_temps_for_local_day("nbm", run_date, cycle,
                                            target_local_date, (6, 48))
    results["models"]["nbm"] = {
        "daily":          daily_minmax(nbm_hourly),
        "n_messages":     len(nbm_hourly),
        "retrieval_seconds": round(time.time() - t0, 2),
    }

    # Load the observed value for this local date
    actuals = json.load(open(ROOT / "data" / "actuals.json"))
    observed = actuals.get(target_local_date, {})
    results["observed"] = {
        "high":        observed.get("high"),
        "low":         observed.get("low"),
        "temp_source": observed.get("temp_source"),
    }

    # Also: what did the LIVE pipeline say on run_date for target_local_date?
    forecasts = json.load(open(ROOT / "data" / "forecasts.json"))
    live = {}
    for r in forecasts:
        if r["logged_date"] == run_date and r["target_date"] == target_local_date:
            live[r["source"]] = {"high": r.get("high"), "low": r.get("low")}
    results["live_comparison"] = live

    return results


if __name__ == "__main__":
    out = run_pilot()
    (ROOT / "backtest" / "pilot_results.json").write_text(json.dumps(out, indent=2))

    print("\n=== Backtest pilot — archive vs live fetch vs observed ===\n")
    print(f"Target date (local ET): {out['target_local_date']}")
    print(f"Model run:              {out['run_date']} {out['cycle']:02d}Z")
    print(f"Point location:         ({out['lat']}, {out['lon']})\n")

    obs = out["observed"]
    print(f"OBSERVED (KRID station via actuals.json):  high {obs['high']}°F, low {obs['low']}°F\n")

    print(f"{'Source':<12} {'High':>5} {'Low':>5} {'N hours':>8} {'Fetch sec':>10}")
    print("-" * 46)
    for m, d in out["models"].items():
        daily = d["daily"]
        print(f"archive-{m:<4} {daily['high'] or '—':>5} {daily['low'] or '—':>5} "
              f"{daily['n_hours']:>8} {d['retrieval_seconds']:>10}")
    for s, v in out["live_comparison"].items():
        print(f"live-{s:<7} {v['high'] or '—':>5} {v['low'] or '—':>5}")

    print(f"\nFull results → backtest/pilot_results.json")

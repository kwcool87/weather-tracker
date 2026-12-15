"""
nbm_temperature_driver.py — evaluate NBM deterministic 2m temperature
forecasts at the 4 replica ASOS stations.

NBM is NOAA's operational blend. The directive called for "explicit
head-to-head comparisons against BAM, NWS, NBM when available."
We've had NBM-PoP salvage for probability, but no temperature
comparison until now.

Procedure:
  For each (station, init), aggregate HRRR-archive-style NBM hourly
  TMP_2m values to daily high/low over the LOCAL-ET day. Score at
  lead 0 against IEM daily high/low from the observations.

The IEM daily observations include temperature high/low (that's what
fetch_actual* in fetch_weather.py is retrieving). Our backtest
observations.py uses MRMS for precip only; for temperature we need
to pull ASOS daily. Let me first check what's in the observation
files.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "nbm_temperature_summary.json"
ROWS_LOG     = ROOT / "backtest" / "nbm_temperature_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")
KELVIN_TO_F = lambda k: (k - 273.15) * 9 / 5 + 32  # noqa


def _daily_tmp_from_nbm(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    {(station, init_iso): {local_day: {high_f, low_f, n_hours}}}
    Computed from HRRR-style hourly TMP_2m records.
    """
    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"temps": []}))
    for r in records:
        if r.get("variable") != "TMP_2m":
            continue
        init_dt = datetime.fromisoformat(r["init_datetime"])
        valid_utc = init_dt + timedelta(hours=r["fxx"])
        local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        out[(r["station_id"], r["init_datetime"])][local_day]["temps"].append(
            KELVIN_TO_F(r["value"]))

    result: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for key, by_day in out.items():
        for day, bucket in by_day.items():
            temps = bucket["temps"]
            if len(temps) < 12:
                continue  # at least half the day
            result[key][day] = {
                "high_f": round(max(temps), 1),
                "low_f":  round(min(temps), 1),
                "n_hours": len(temps),
            }
    return result


def run():
    archive = load_archive("nbm")
    daily = _daily_tmp_from_nbm(archive)

    obs = load_observations()
    # obs[station][date] includes precip_in; may or may not include high/low
    # Check observation structure first
    sample = next(iter(next(iter(obs.values())).values()), None)
    if sample:
        print(f"Observation keys: {list(sample.keys())}")

    # Score rows
    rows = []
    for (station, init_iso), by_day in daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket:
            continue
        o_rec = obs.get(station, {}).get(init_local, {})
        rows.append({
            "station":     station,
            "target_date": init_local,
            "nbm_high":    bucket["high_f"],
            "nbm_low":     bucket["low_f"],
            "n_hours":     bucket["n_hours"],
            "obs_high":    o_rec.get("high_f") or o_rec.get("high"),
            "obs_low":     o_rec.get("low_f") or o_rec.get("low"),
        })

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")

    # Score only rows with observations
    scored = [r for r in rows
              if r["obs_high"] is not None and r["obs_low"] is not None]

    by_station = defaultdict(list)
    for r in scored:
        by_station[r["station"]].append(r)

    per_station = {}
    for station, rr in by_station.items():
        if len(rr) < 5:
            continue
        hi_errs = [r["nbm_high"] - r["obs_high"] for r in rr]
        lo_errs = [r["nbm_low"]  - r["obs_low"]  for r in rr]
        per_station[station] = {
            "n":           len(rr),
            "high_mae":    round(sum(abs(e) for e in hi_errs) / len(hi_errs), 2),
            "high_bias":   round(sum(hi_errs) / len(hi_errs), 2),
            "low_mae":     round(sum(abs(e) for e in lo_errs) / len(lo_errs), 2),
            "low_bias":    round(sum(lo_errs) / len(lo_errs), 2),
        }

    SUMMARY_PATH.write_text(json.dumps({
        "stations":    sorted(per_station.keys()),
        "per_station": per_station,
        "n_rows_total":      len(rows),
        "n_rows_scored":     len(scored),
    }, indent=2))

    print(f"\nTotal rows: {len(rows)}; scored: {len(scored)}")
    if not scored:
        print("\nNo scorable rows — observations don't yet include high/low temperatures")
        print("for the NBM target dates. Infrastructure built; needs daily ASOS")
        print("temperature observations acquired alongside MRMS precip.")
        return

    print(f"\n=== NBM 2m temperature at 4 replica stations (lead 0) ===\n")
    print(f"{'Station':<8} {'N':>4} {'HighMAE':>8} {'HighBias':>9} "
          f"{'LowMAE':>7} {'LowBias':>9}")
    print("-" * 50)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n']:>4} {r['high_mae']:>8.2f} "
              f"{r['high_bias']:>+9.2f} {r['low_mae']:>7.2f} "
              f"{r['low_bias']:>+9.2f}")


if __name__ == "__main__":
    run()

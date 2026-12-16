"""
observations.py — historical daily observations for the replica stations.

For each station in `backtest_stations()`, pull daily summaries from the
Iowa Environmental Mesonet's ASOS endpoint — the same source the live
weather-tracker's `station_temps()` uses for KRID daily high/low, just
parameterised across a date range.

Daily summary fields captured:
  - high        (°F, ASOS max_tmpf)
  - low         (°F, ASOS min_tmpf)
  - precip_in   (inches, ASOS pday)
  - min_dwpf    (°F, min dew point)
  - max_dwpf    (°F, max dew point)
  - sknt_max    (kt, max wind speed)

Persistence: backtest/data/observations/<station>.jsonl, append-only,
dedup-on-read by (station_id, date). Resumable like the forecast
acquisition — a repeat run with the same window does zero duplicate
work.

Precipitation from ASOS is approximate — the "pday" field is the
calendar-day accumulation reported by the station. For multi-location
backtesting of precip this is good enough; for the primary FTCY point
the live tracker already uses MRMS multi-sensor QPE via the IEM REST
API (`iemre/daily`) and that remains the authoritative source where it
exists.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

import requests

from backtest.stations import backtest_stations, STATIONS

ROOT = Path(__file__).resolve().parent.parent
OBS_DIR = ROOT / "backtest" / "data" / "observations"

IEM_DAILY_URL = "https://mesonet.agron.iastate.edu/api/1/daily.json"
IEM_MRMS_URL  = "https://mesonet.agron.iastate.edu/iemre/daily"
IEM_HOURLY_URL = "https://mesonet.agron.iastate.edu/iemre/hourly"

# Plausibility — same spirit as the forecast datastore's range checks.
# Values outside these bounds flag a probable sensor glitch and are
# rejected before entering the store.
PLAUSIBLE = {
    "high":     (-60.0, 130.0),
    "low":      (-80.0, 110.0),
    "precip_in": (0.0, 30.0),
    "min_dwpf": (-80.0, 100.0),
    "max_dwpf": (-80.0, 100.0),
    "sknt_max": (0.0, 200.0),
    # Snowfall and snow depth, added for directive #6 historical
    # snowfall research. ASOS `snow` is daily snowfall in inches,
    # `snowd` is snow depth at observation time.
    "snow_in":  (0.0, 60.0),
    "snowd_in": (0.0, 100.0),
}


def _station_path(station_id: str) -> Path:
    OBS_DIR.mkdir(parents=True, exist_ok=True)
    return OBS_DIR / f"{station_id}.jsonl"


def existing_dates(station_id: str, require_fields: tuple = ()) -> set[str]:
    """
    Return dates already in the store for this station.

    When `require_fields` is non-empty, only count dates where EVERY
    named field is non-None. This lets a re-run refill dates that were
    stored with missing precipitation (because ASOS pday was absent)
    so the MRMS fallback added later can populate them.
    """
    p = _station_path(station_id)
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "date" not in r:
            continue
        if require_fields and any(r.get(f) is None for f in require_fields):
            continue
        out.add(r["date"])
    return out


def _plausible(field: str, value) -> bool:
    if value is None:
        return False
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    lo, hi = PLAUSIBLE[field]
    return lo <= v <= hi


def fetch_station_day(station: dict, iso_date: str, timeout: int = 20) -> dict | None:
    """Return a shaped observation record or None on failure.

    Precipitation is a two-source lookup:
      1. ASOS `pday` for the station (from /api/1/daily.json).
      2. MRMS QPE at the station's lat/lon (from /iemre/daily/.../json)
         — much more reliable than ASOS tipping buckets for daily
         accumulation. Falls back from (1) to (2) when `pday` is None.

    The live weather tracker uses the same MRMS endpoint for its
    primary location's actual precipitation; we're just applying the
    same approach at the replicas.
    """
    network = station.get("network")
    if not network:
        return None   # ZIP-centroid "stations" have no network
    try:
        r = requests.get(IEM_DAILY_URL, params={
            "station": station["id"], "network": network, "date": iso_date,
        }, timeout=timeout)
        r.raise_for_status()
    except Exception:
        return None
    rows = (r.json() or {}).get("data") or []
    if not rows:
        return None
    row = rows[0]
    out = {"station_id": station["id"], "network": network, "date": iso_date}
    for field, iem_key in (("high", "max_tmpf"), ("low", "min_tmpf"),
                           ("precip_in", "pday"),
                           ("min_dwpf", "min_dwpf"), ("max_dwpf", "max_dwpf"),
                           ("sknt_max", "max_sknt"),
                           ("snow_in", "snow"), ("snowd_in", "snowd")):
        raw = row.get(iem_key)
        out[field] = round(float(raw), 2) if _plausible(field, raw) else None

    # Fall back to MRMS QPE at the station's lat/lon when ASOS pday is
    # absent or implausible. MRMS is radar + gauge multi-sensor QPE and
    # tends to be more reliable than a single tipping-bucket gauge.
    if out["precip_in"] is None and station.get("lat") is not None:
        try:
            lat, lon = station["lat"], station["lon"]
            rm = requests.get(f"{IEM_MRMS_URL}/{iso_date}/{lat}/{lon}/json",
                              timeout=timeout)
            rm.raise_for_status()
            mdata = rm.json().get("data") or []
            if mdata:
                mval = mdata[0].get("mrms_precip_in")
                if mval is not None and _plausible("precip_in", mval):
                    out["precip_in"] = round(float(mval), 2)
                    out["precip_source"] = "mrms"
        except Exception:
            pass
    else:
        if out["precip_in"] is not None:
            out["precip_source"] = "asos"

    out["retrieved_at"] = datetime.now(timezone.utc).isoformat()
    return out


def write_records(station_id: str, records: list[dict]) -> int:
    if not records:
        return 0
    p = _station_path(station_id)
    with open(p, "a") as fp:
        for r in records:
            fp.write(json.dumps(r) + "\n")
    return len(records)


def acquire(start: str, end: str, stations: list[dict] | None = None,
            sleep_between: float = 0.05,
            require_precip: bool = True,
            require_snow_field: bool = False) -> dict:
    """
    Pull daily observations for every station over [start, end].

    IEM is modest-traffic; we're polite with a small inter-call sleep.

    When require_precip is True (default), days whose stored record is
    missing precip_in are re-fetched — this lets the MRMS fallback fill
    them in without re-fetching dates that already have complete data.

    When require_snow_field is True, days whose stored record lacks the
    snow_in key entirely are re-fetched — useful for backfilling the
    snowfall-observation columns added for directive #6.
    """
    stations = stations or [s for s in backtest_stations() if s.get("network")]
    counts: dict[str, int] = {}
    skipped = 0
    missing: list[str] = []
    t0 = time.time()
    for s in stations:
        req_fields = []
        if require_precip:
            req_fields.append("precip_in")
        if require_snow_field:
            # Treat 0 and >0 both as "present"; we only want to refill
            # rows where the key itself was never stored. existing_dates
            # treats any None as missing, so passing snow_in here will
            # exclude dates that don't have a stored snow_in value.
            req_fields.append("snow_in")
        req = tuple(req_fields)
        already = existing_dates(s["id"], require_fields=req)
        records: list[dict] = []
        d = date.fromisoformat(start)
        end_d = date.fromisoformat(end)
        while d <= end_d:
            iso = d.isoformat()
            if iso not in already:
                rec = fetch_station_day(s, iso)
                if rec is None:
                    missing.append(f"{s['id']}:{iso}")
                else:
                    records.append(rec)
                time.sleep(sleep_between)
            else:
                skipped += 1
            d += timedelta(days=1)
        counts[s["id"]] = write_records(s["id"], records)
    elapsed = time.time() - t0
    print(f"[obs] DONE in {elapsed:.1f}s. "
          f"Wrote per-station: {counts}. "
          f"Skipped (already present): {skipped}. "
          f"Fetch failures: {len(missing)}")
    return {
        "elapsed":     round(elapsed, 1),
        "counts":      counts,
        "skipped":     skipped,
        "missing":     missing[:20],
        "missing_total": len(missing),
    }


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
MM_TO_IN = 0.0393700787


def _fetch_hourly_openmeteo(station: dict, iso_date: str, timeout: int = 30) -> list[dict] | None:
    """
    Fetch 24 hourly precipitation values for a UTC date from Open-Meteo's
    archive API (which serves ERA5 / interpolated station data). Returns
    list of {hour_utc, precip_in} or None on failure.

    Open-Meteo returns precipitation in mm; convert to inches to match
    the rest of the pipeline. Times are returned in the requested
    timezone — we request UTC so hour_utc indexing is direct.
    """
    lat = station.get("lat")
    lon = station.get("lon")
    if lat is None or lon is None:
        return None
    try:
        r = requests.get(OPEN_METEO_ARCHIVE_URL, params={
            "latitude":  lat, "longitude": lon,
            "start_date": iso_date, "end_date": iso_date,
            "hourly":   "precipitation",
            "timezone": "UTC",
        }, timeout=timeout)
        r.raise_for_status()
    except Exception:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    h = data.get("hourly") or {}
    times = h.get("time") or []
    precips = h.get("precipitation") or []
    if not times or not precips:
        return None
    out = []
    for i, (t, p) in enumerate(zip(times, precips)):
        if p is None:
            continue
        try:
            pf = float(p)
        except (TypeError, ValueError):
            continue
        # Open-Meteo returns mm; convert to inches.
        pi = pf * MM_TO_IN
        if not (0.0 <= pi <= 10.0):
            continue
        out.append({"hour_utc": i, "precip_in": round(pi, 4)})
    return out or None


def _fetch_hourly_iem(station: dict, iso_date: str, timeout: int = 30) -> list[dict] | None:
    """Original IEM /iemre/hourly MRMS fetcher — known to fail; kept as
    fallback for future retry.
    """
    lat = station.get("lat")
    lon = station.get("lon")
    if lat is None or lon is None:
        return None
    try:
        r = requests.get(f"{IEM_HOURLY_URL}/{iso_date}/{lat}/{lon}/json",
                          timeout=timeout)
        r.raise_for_status()
    except Exception:
        return None
    data = r.json().get("data") or []
    out = []
    for i, row in enumerate(data):
        v = row.get("mrms_precip_in") if "mrms_precip_in" in row else row.get("precip_in")
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not (0.0 <= f <= 10.0):   # per-hour plausibility
            continue
        out.append({"hour_utc": i, "precip_in": round(f, 4)})
    return out or None


def fetch_hourly_mrms(station: dict, iso_date: str, timeout: int = 30) -> list[dict] | None:
    """
    Fetch 24 hourly precipitation values for a station/date.

    PRIMARY: Open-Meteo archive (works from GitHub Actions runners).
    FALLBACK: IEM /iemre/hourly — currently broken but kept for parity.

    Returns list of {hour_utc, precip_in} or None.
    """
    out = _fetch_hourly_openmeteo(station, iso_date, timeout=timeout)
    if out:
        return out
    return _fetch_hourly_iem(station, iso_date, timeout=timeout)


def _hourly_path(station_id: str) -> Path:
    p = OBS_DIR / "hourly"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{station_id}.jsonl"


def acquire_hourly(start: str, end: str, stations: list[dict] | None = None,
                    sleep_between: float = 0.1) -> dict:
    """Pull hourly MRMS for every station over [start, end]."""
    stations = stations or [s for s in backtest_stations() if s.get("lat") is not None]
    counts, missing = {}, []
    import time
    t0 = time.time()
    for s in stations:
        p = _hourly_path(s["id"])
        # Resumability: dates already in the hourly file are skipped
        existing_days = set()
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    if "date" in r:
                        existing_days.add(r["date"])
                except json.JSONDecodeError:
                    continue
        d = date.fromisoformat(start)
        end_d = date.fromisoformat(end)
        new_records = []
        while d <= end_d:
            iso = d.isoformat()
            if iso not in existing_days:
                hourly = fetch_hourly_mrms(s, iso)
                if hourly is None:
                    missing.append(f"{s['id']}:{iso}")
                else:
                    new_records.append({
                        "station_id": s["id"], "date": iso,
                        "hourly": hourly,
                        "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    })
                time.sleep(sleep_between)
            d += timedelta(days=1)
        if new_records:
            with open(p, "a") as fp:
                for r in new_records:
                    fp.write(json.dumps(r) + "\n")
        counts[s["id"]] = len(new_records)
    elapsed = time.time() - t0
    print(f"[hourly] DONE in {elapsed:.1f}s. Wrote per-station: {counts}. "
          f"Failures: {len(missing)}")
    return {"elapsed": round(elapsed, 1),
            "counts": counts, "missing": missing[:20],
            "missing_total": len(missing)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-12-05")
    ap.add_argument("--end",   default="2026-12-13")
    ap.add_argument("--stations", nargs="+",
                    help="station IDs (default: all backtest_stations with a network)")
    ap.add_argument("--hourly", action="store_true",
                    help="pull hourly MRMS QPE instead of daily summaries")
    ap.add_argument("--require-snow", action="store_true",
                    help="re-fetch days whose stored record lacks snow_in "
                         "(for backfilling directive-#6 snowfall columns)")
    args = ap.parse_args()
    stations = None
    if args.stations:
        by_id = {s["id"]: s for s in STATIONS}
        stations = [by_id[sid] for sid in args.stations if sid in by_id]
    if args.hourly:
        acquire_hourly(args.start, args.end, stations=stations)
    else:
        acquire(args.start, args.end, stations=stations,
                require_snow_field=args.require_snow)


if __name__ == "__main__":
    main()

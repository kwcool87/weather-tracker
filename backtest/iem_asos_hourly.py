"""
iem_asos_hourly.py — fetch hourly precipitation from IEM's ASOS
request service (direct gauge measurements).

Directive #2: "quality-controlled hourly gauge measurements." IEM
archives ASOS METAR reports and exposes them via
https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py

Fields of interest:
  station: 4-letter ICAO (KIND, KCMH, KDAY, KSPI, KFTW...)
  data=p01i: 1-hour liquid precipitation inches (ASOS tipping-bucket)
  year1..year2, month1..month2, day1..day2: date range
  tz=UTC: force UTC timestamps
  format=onlycomma: CSV output with just the requested data

This is DIRECT gauge data (not reanalysis), aligning with the
directive's requirement for independent observation sources.

Known limits:
  - p01i is reset at :00 (end-of-hour accumulation)
  - Missing values appear as "M" or empty
  - Trace amounts (<0.01") appear as "T"
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import requests

from backtest.stations import backtest_stations

ROOT = Path(__file__).resolve().parent.parent
IEM_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

# ASOS stations we track. Map backtest station IDs to ASOS ICAO
# codes. Our station IDs are already ICAO without K prefix for ASOS
# in CONUS.
STATION_TO_ICAO = {
    "IND":  "KIND",   # Indianapolis
    "CMH":  "KCMH",   # Columbus OH
    "DAY":  "KDAY",   # Dayton OH
    "SPI":  "KSPI",   # Springfield IL
    "FTCY": None,     # FTCY (Fountain City IN) is not an ASOS;
                      # closest ASOS is KRID (Richmond, IN, ~15 mi)
}


def fetch_asos_hourly(station_icao: str, start_date: str, end_date: str,
                       timeout: int = 60) -> list[dict]:
    """
    Fetch hourly p01i (1-hour precipitation inches) for one ASOS
    station and date range (inclusive, YYYY-MM-DD).

    Returns [{"valid_utc": iso, "precip_in": float or None}, ...].
    """
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt   = datetime.strptime(end_date,   "%Y-%m-%d")
    params = {
        "station": station_icao,
        "data":    "p01i",
        "year1":   start_dt.year,  "month1": start_dt.month, "day1": start_dt.day,
        "year2":   end_dt.year,    "month2": end_dt.month,   "day2": end_dt.day,
        "tz":      "UTC",
        "format":  "onlycomma",
        "latlon":  "no",
        "missing": "M",
        "trace":   "T",
    }
    r = requests.get(IEM_URL, params=params, timeout=timeout)
    r.raise_for_status()

    rows = list(csv.DictReader(io.StringIO(r.text)))
    out = []
    for row in rows:
        valid = row.get("valid")
        p_raw = row.get("p01i")
        if not valid:
            continue
        # p01i format: "0.00", "M" (missing), "T" (trace), or empty
        if p_raw in (None, "", "M"):
            precip_in = None
        elif p_raw == "T":
            precip_in = 0.005  # convention: trace = 0.005"
        else:
            try:
                precip_in = float(p_raw)
            except ValueError:
                precip_in = None
        # Parse valid timestamp (IEM reports local-naive UTC)
        try:
            dt = datetime.strptime(valid, "%Y-%m-%d %H:%M").replace(
                tzinfo=timezone.utc)
        except ValueError:
            continue
        out.append({"valid_utc": dt.isoformat(), "precip_in": precip_in})
    return out


def acquire_iem_hourly(start: str, end: str,
                       stations: list[dict] | None = None) -> dict:
    """
    Fetch hourly ASOS p01i for every station in [start, end].
    Writes per-station JSONL under IEM_DIR.
    """
    stations = stations or backtest_stations()
    IEM_DIR.mkdir(parents=True, exist_ok=True)

    counts = {}
    errors = []
    for s in stations:
        sid = s["id"]
        icao = STATION_TO_ICAO.get(sid)
        if icao is None:
            errors.append({"station": sid, "error": "no ASOS mapping"})
            counts[sid] = 0
            continue
        path = IEM_DIR / f"{sid}.jsonl"

        # Dedup set of existing timestamps
        existing_ts = set()
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    existing_ts.add(r["valid_utc"])
                except (json.JSONDecodeError, KeyError):
                    continue

        try:
            fetched = fetch_asos_hourly(icao, start, end)
        except Exception as e:
            errors.append({"station": sid, "error": str(e)[:200]})
            counts[sid] = 0
            continue

        new_records = []
        for row in fetched:
            if row["valid_utc"] in existing_ts:
                continue
            new_records.append({
                "station_id":   sid,
                "icao":         icao,
                "valid_utc":    row["valid_utc"],
                "precip_in":    row["precip_in"],
                "source":       "iem_asos_p01i",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
            })
        if new_records:
            with open(path, "a") as fp:
                for r in new_records:
                    fp.write(json.dumps(r) + "\n")
        counts[sid] = len(new_records)
    return {"counts": counts, "errors": errors[:20]}


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        start, end = sys.argv[1], sys.argv[2]
    else:
        start, end = "2026-11-01", "2026-11-07"
    print(f"IEM ASOS hourly: {start} → {end}")
    print(json.dumps(acquire_iem_hourly(start, end), indent=2))

"""
engine/current_obs.py — fetch the latest ASOS observation for KRID.

Observations are explicitly permitted per the project directive:
"Current observed conditions and observed radar do not need to be
independently generated." We use IEM's cgi-bin/request/asos.py endpoint,
which is already validated and in use by backtest/iem_asos_hourly.py.

The returned "is_currently_wet" flag is used by the live engine's
operating-window guardrail: if the latest hourly observation shows
measurable precipitation, we must not display >50% dry probability
for forecast windows that START NOW. Doing so would represent an
actively raining condition as "high confidence dry."
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
STATION_ICAO = "RID"           # Richmond Municipal, IN — nearest ASOS to FTCY (~15 mi SSE)
STATION_NAME = "Richmond Municipal, IN"
DISTANCE_MI = 15

# Threshold for "is it raining now" guardrail. Trace amounts count as
# IEM reports 0.005" for trace — anything above that means the sensor
# detected actual precipitation in the last hour.
WET_THRESHOLD_IN = 0.005


def fetch_latest_observation(station_icao: str = STATION_ICAO,
                              lookback_hours: int = 6) -> dict | None:
    """Return the most recent ASOS observation in the last `lookback_hours`.

    Fields returned: valid_utc (ISO), temperature_f, dewpoint_f,
    relative_humidity, wind_speed_mph, wind_direction_deg,
    wind_gust_mph, pressure_altimeter_in, visibility_mi,
    precip_last_hour_in, sky_cover, present_weather_codes,
    raw_metar, is_currently_wet (bool), source.

    Returns None when IEM is unreachable or has no recent data.
    """
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=lookback_hours)
    params = {
        "station": station_icao,
        # Full suite of commonly-available sensor channels. IEM silently
        # drops any that aren't published at this station.
        "data":    "tmpf,dwpf,relh,drct,sknt,gust,alti,mslp,p01i,vsby,skyc1,wxcodes,metar",
        "year1":   start.year, "month1": start.month, "day1": start.day,
        "hour1":   start.hour, "minute1": 0,
        "year2":   now.year,   "month2": now.month,   "day2": now.day,
        "hour2":   now.hour,   "minute2": 59,
        "tz":      "UTC",
        "format":  "onlycomma",
        "latlon":  "no",
        "missing": "M",
        "trace":   "T",
        "report_type": "3,4",  # routine + special METARs
    }
    qs = urllib.parse.urlencode(params)
    url = f"{IEM_URL}?{qs}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cool-weather-engine/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"[obs {station_icao}] IEM unreachable: {e}", file=sys.stderr)
        return None

    rows = list(csv.DictReader(io.StringIO(body)))
    if not rows:
        print(f"[obs {station_icao}] IEM returned no rows", file=sys.stderr)
        return None

    # Latest row with a parseable timestamp and at least one real field.
    latest = None
    for r in reversed(rows):
        valid = r.get("valid")
        if not valid:
            continue
        try:
            dt = datetime.strptime(valid, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        # Row with no actual sensor data is useless.
        if all((r.get(k) in (None, "", "M"))
               for k in ("tmpf", "dwpf", "sknt", "mslp", "alti", "p01i")):
            continue
        latest = (dt, r)
        break

    if latest is None:
        print(f"[obs {station_icao}] no usable observation in last {lookback_hours} h", file=sys.stderr)
        return None

    dt, row = latest
    precip_last = _maybe_float_trace(row.get("p01i"))
    is_wet = precip_last is not None and precip_last >= WET_THRESHOLD_IN

    out = {
        "station":               station_icao,
        "station_name":          STATION_NAME,
        "distance_mi":           DISTANCE_MI,
        "observation_time_utc":  dt.isoformat(),
        "observation_age_min":   int((datetime.now(timezone.utc) - dt).total_seconds() / 60),
        "temperature_f":         _maybe_float(row.get("tmpf")),
        "dewpoint_f":            _maybe_float(row.get("dwpf")),
        "relative_humidity":     _maybe_float(row.get("relh")),
        "wind_speed_mph":        _kt_to_mph(_maybe_float(row.get("sknt"))),
        "wind_gust_mph":         _kt_to_mph(_maybe_float(row.get("gust"))),
        "wind_direction_deg":    _maybe_float(row.get("drct")),
        "pressure_altimeter_in": _maybe_float(row.get("alti")),
        "pressure_sea_level_mb": _maybe_float(row.get("mslp")),
        "visibility_mi":         _maybe_float(row.get("vsby")),
        "sky_cover":             _maybe_str(row.get("skyc1")),
        "present_weather_codes": _maybe_str(row.get("wxcodes")),
        "precip_last_hour_in":   precip_last,
        "is_currently_wet":      is_wet,
        "wet_source":            "p01i>=0.005in" if is_wet else None,
        "raw_metar":             _maybe_str(row.get("metar")),
        "source":                "IEM ASOS /cgi-bin/request/asos.py",
    }
    return out


def _maybe_float(v):
    if v is None or v == "" or v == "M":
        return None
    try:
        return round(float(v), 2)
    except (TypeError, ValueError):
        return None


def _maybe_float_trace(v):
    """p01i uses 'T' for trace; honor it as 0.005"."""
    if v in (None, "", "M"):
        return None
    if v == "T":
        return 0.005
    try:
        return round(float(v), 3)
    except (TypeError, ValueError):
        return None


def _maybe_str(v):
    if v in (None, "", "M"):
        return None
    return v


def _kt_to_mph(kt):
    if kt is None:
        return None
    return round(kt * 1.15078, 1)


if __name__ == "__main__":
    import json
    obs = fetch_latest_observation()
    print(json.dumps(obs, indent=2))

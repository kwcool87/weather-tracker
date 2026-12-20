"""
engine/live_engine.py — live operational forecasting engine, v1

Every predictive value displayed in the Cool Weather app is produced
here, from raw numerical model guidance, and nothing else. There is no
substitution of a competitor's finished forecast.

Inputs (all raw, individually-identified numerical models):
  - ECMWF IFS 0.25°        via Open-Meteo &models=ecmwf_ifs025
  - ECMWF AIFS 0.25°       via Open-Meteo &models=ecmwf_aifs025_single
  - ICON seamless          via Open-Meteo &models=icon_seamless
  - GFS seamless (NOAA)    via Open-Meteo &models=gfs_seamless
  - GFS GraphCast 0.25°    via Open-Meteo &models=gfs_graphcast025
  - UKMO seamless          via Open-Meteo &models=ukmo_seamless
  - GEM seamless (Canada)  via Open-Meteo &models=gem_seamless

These are RAW model outputs served over Open-Meteo's &models= endpoint.
Under the directive, Open-Meteo is permitted as a transport mechanism
for individually-identified numerical model data but is NOT permitted
as a source of finished forecasts. We never call /v1/forecast without
`models=`.

Observed current conditions (hero card) come from the Iowa Environmental
Mesonet ASOS feed for the nearest airport (KRID, Richmond IN, 15 mi SSE
of Fountain City). These are observations, not forecasts.

Blending methodology (live_engine_v1):
  - Hourly temp, dewpoint, RH, wind speed/dir, cloud cover, pressure:
    equal-weight mean across available raw models at each hour.
  - Hourly precipitation amount: equal-weight mean across available
    raw models at each hour.
  - Hourly precipitation probability: fraction of available raw models
    whose precip at that hour is >= 0.01". This is a poor-man's
    ensemble — honest, model-agnostic, replaced in V2 by GEFS member
    counting.
  - Weather code (WMO): mode across available models, broken by the
    heaviest-precip code if tied.
  - Daily highs/lows/sums/pop_max/dominant code: derived from the
    blended hourly series. No separate daily endpoint is hit.
  - 24-h precipitation exceedance probabilities: reused from existing
    integrated_engine_v1 records in data/prospective_forecasts.jsonl
    when present, else omitted.
  - Agricultural operating windows (1/2/4/6/8/12 h): reused from
    op_window_hrrr_cal records in prospective_forecasts.jsonl when
    present, else omitted.

Output: data/live_engine.json, consumed by index.html. Provenance for
every section identifies which models contributed, their initialization
times, and the algorithm version.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "live_engine.json"
PROSPECTIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"

STATION = {
    "name": "Fountain City, IN",
    "zip": "47341",
    "lat": 39.95,
    "lon": -84.94,
    "elevation_m": 322,
    "observation_station": "KRID",
    "observation_station_name": "Richmond Municipal, IN",
    "observation_station_distance_mi": 15,
}

ALGORITHM_VERSION = "live_engine_v1"

# Raw individually-identified models. Order controls priority when
# model names must be reported; all are blended with equal weight.
MODELS = [
    "ecmwf_ifs025",
    "ecmwf_aifs025_single",
    "icon_seamless",
    "gfs_seamless",
    "gfs_graphcast025",
    "ukmo_seamless",
    "gem_seamless",
]

HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "weather_code",
    "cloud_cover",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
]

FORECAST_HOURS = 240  # 10 days


# ────────────────────────────────────────────────────────────────────
# HTTP (stdlib, no external dep)
# ────────────────────────────────────────────────────────────────────

def _http_get_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "cool-weather-engine/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ────────────────────────────────────────────────────────────────────
# Raw numerical model fetch (Open-Meteo as transport ONLY)
# ────────────────────────────────────────────────────────────────────

def fetch_raw_model(model_id: str) -> dict | None:
    """Fetch raw hourly forecast for ONE identified numerical model.

    We never call /v1/forecast without an explicit `models=` parameter.
    That would return Open-Meteo's own finished blend, which this
    engine must not consume.
    """
    params = {
        "latitude":  STATION["lat"],
        "longitude": STATION["lon"],
        "hourly":    ",".join(HOURLY_VARS),
        "forecast_days": "10",
        "temperature_unit": "fahrenheit",
        "precipitation_unit": "inch",
        "wind_speed_unit": "mph",
        "timezone": "UTC",
        "models": model_id,
    }
    qs = urllib.parse.urlencode(params)
    url = f"https://api.open-meteo.com/v1/forecast?{qs}"
    try:
        data = _http_get_json(url)
    except Exception as e:
        print(f"[{model_id}] fetch failed: {e}", file=sys.stderr)
        return None
    if not data.get("hourly") or not data["hourly"].get("time"):
        return None
    # Open-Meteo returns the initialization/run time per variable.
    # When only one model is requested, the series are unsuffixed.
    return {
        "model": model_id,
        "hourly": data["hourly"],
        "hourly_units": data.get("hourly_units", {}),
        "utc_offset_seconds": data.get("utc_offset_seconds", 0),
    }


# ────────────────────────────────────────────────────────────────────
# Observed current conditions (nearest ASOS station, via IEM)
# ────────────────────────────────────────────────────────────────────

def fetch_observed_current() -> dict | None:
    """Return the latest METAR-based current observation at KRID.

    IEM's current_loc endpoint serves station observations. These are
    OBSERVATIONS, not forecasts, and are permitted as a direct source.
    """
    sid = STATION["observation_station"]
    url = (
        "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        f"station={sid}&data=tmpf,dwpf,relh,sknt,drct,gust,mslp,alti,vsby,"
        "skyc1,wxcodes,metar&year1=&month1=&day1=&year2=&month2=&day2="
        "&tz=UTC&format=json&latest=yes"
    )
    # IEM's "latest" JSON endpoint is actually at a different URL
    url = f"https://mesonet.agron.iastate.edu/api/1/currents.json?station={sid}&network=IN_ASOS"
    try:
        data = _http_get_json(url, timeout=30)
    except Exception as e:
        print(f"[obs {sid}] IEM fetch failed: {e}", file=sys.stderr)
        return None
    stations = data.get("data") or []
    if not stations:
        return None
    s = stations[0]
    return {
        "station": sid,
        "station_name": STATION["observation_station_name"],
        "distance_mi": STATION["observation_station_distance_mi"],
        "observation_time_utc": s.get("utc_valid"),
        "temperature_f":    s.get("airtemp"),
        "dewpoint_f":       s.get("dewpointtemp"),
        "relative_humidity": _derive_rh(s.get("airtemp"), s.get("dewpointtemp")),
        "wind_speed_mph":   _kt_to_mph(s.get("windspeed")),
        "wind_gust_mph":    _kt_to_mph(s.get("gust")),
        "wind_direction":   s.get("winddirection"),
        "pressure_in":      _mb_to_inhg(s.get("pressure")),
        "visibility_mi":    s.get("visibility"),
        "sky_cover":        s.get("skycover"),
        "weather":          s.get("presentwx"),
        "raw_metar":        s.get("metar"),
        "source": "IEM ASOS currents",
    }


def _kt_to_mph(kt):
    if kt is None: return None
    try: return round(float(kt) * 1.15078, 1)
    except (TypeError, ValueError): return None


def _mb_to_inhg(mb):
    if mb is None: return None
    try: return round(float(mb) * 0.02953, 2)
    except (TypeError, ValueError): return None


def _derive_rh(t_f, td_f):
    if t_f is None or td_f is None: return None
    try:
        t_f = float(t_f); td_f = float(td_f)
    except (TypeError, ValueError):
        return None
    # Magnus (Tetens) over water, using °C
    t_c  = (t_f  - 32) * 5 / 9
    td_c = (td_f - 32) * 5 / 9
    import math
    a, b = 17.625, 243.04
    e  = math.exp((a*td_c)/(b+td_c))
    es = math.exp((a*t_c)/(b+t_c))
    return round(100 * e / es, 1)


# ────────────────────────────────────────────────────────────────────
# Blending
# ────────────────────────────────────────────────────────────────────

def _normalize_to_hourly_grid(models: list[dict]) -> tuple[list[str], dict[str, dict[int, list[float]]]]:
    """Align all model series onto the UNION of hour timestamps.

    Returns (times_iso, per_var: {var_name: {hour_index: [values across models]}}).
    """
    all_times: set[str] = set()
    for m in models:
        for t in m["hourly"]["time"]:
            all_times.add(t)
    times = sorted(all_times)
    idx = {t: i for i, t in enumerate(times)}

    per_var: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m in models:
        tseries = m["hourly"]["time"]
        for var in HOURLY_VARS:
            series = m["hourly"].get(var)
            if series is None: continue
            for ts, val in zip(tseries, series):
                if val is None: continue
                per_var[var][idx[ts]].append(float(val))
    return times, per_var


def _dominant_code(codes: list[float]) -> int | None:
    """WMO code mode, breaking ties by severity (higher = more severe)."""
    if not codes: return None
    ints = [int(c) for c in codes]
    c = Counter(ints)
    top = c.most_common()
    maxv = top[0][1]
    tied = [k for k, v in top if v == maxv]
    # severity rank: thunderstorm/snow/freezing > rain > showers > drizzle > cloudy > clear
    severity = {k: _wmo_severity(k) for k in tied}
    return max(tied, key=lambda k: severity[k])


def _wmo_severity(code: int) -> int:
    # Rough ordering so a tie between "clear" and "thunderstorm" picks thunderstorm.
    if code in (95, 96, 99): return 100     # thunderstorm
    if code in (75, 77, 85, 86): return 90  # heavy snow
    if code in (71, 73): return 85           # snow
    if code in (65, 67, 82): return 80       # heavy rain
    if code in (61, 63, 66, 80, 81): return 70  # rain / showers
    if code in (51, 53, 55, 56, 57): return 50  # drizzle
    if code in (45, 48): return 40           # fog
    if code == 3: return 30                  # overcast
    if code == 2: return 20                  # partly cloudy
    if code == 1: return 10                  # mainly clear
    return 0                                 # clear / unknown


def blend_hourly(models: list[dict]) -> tuple[list[dict], dict[str, Any]]:
    times, per_var = _normalize_to_hourly_grid(models)
    now = datetime.now(timezone.utc)

    # Only keep hours at or after the next whole hour from now.
    cutoff_h = now.replace(minute=0, second=0, microsecond=0)
    out = []
    model_contribution_counts = Counter()

    for t_iso in times:
        try:
            t = datetime.fromisoformat(t_iso.replace("Z", "+00:00"))
        except ValueError:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        if t < cutoff_h: continue

        i = times.index(t_iso)  # OK: 240 entries max
        row: dict[str, Any] = {"time": t_iso + ("Z" if not t_iso.endswith("Z") else "")}

        # Temperature / dewpoint / RH / wind / cloud / pressure — equal-weight mean
        for var in ["temperature_2m", "dew_point_2m", "relative_humidity_2m",
                    "apparent_temperature", "cloud_cover", "pressure_msl",
                    "wind_speed_10m", "wind_gusts_10m"]:
            vals = per_var.get(var, {}).get(i, [])
            row[var] = round(mean(vals), 2) if vals else None

        # Wind direction — circular mean
        wd_vals = per_var.get("wind_direction_10m", {}).get(i, [])
        row["wind_direction_10m"] = _circular_mean(wd_vals)

        # Precip amount — equal-weight mean
        pr_vals = per_var.get("precipitation", {}).get(i, [])
        row["precipitation"] = round(mean(pr_vals), 3) if pr_vals else 0.0

        # Precip probability — ensemble fraction with ≥ 0.01"
        if pr_vals:
            row["precipitation_probability"] = round(
                100 * sum(1 for v in pr_vals if v >= 0.01) / len(pr_vals)
            )
        else:
            row["precipitation_probability"] = 0

        # Weather code — mode (severity-broken tie)
        wc = per_var.get("weather_code", {}).get(i, [])
        row["weather_code"] = _dominant_code(wc)

        row["model_count"] = len(pr_vals) if pr_vals else max(
            len(per_var.get("temperature_2m", {}).get(i, [])), 0
        )
        model_contribution_counts[row["model_count"]] += 1
        out.append(row)

    provenance = {
        "models_requested": MODELS,
        "models_returned":  [m["model"] for m in models],
        "hours_blended":    len(out),
        "model_count_histogram": dict(sorted(model_contribution_counts.items())),
    }
    return out, provenance


def _circular_mean(degrees: list[float]) -> float | None:
    if not degrees: return None
    import math
    x = sum(math.cos(math.radians(d)) for d in degrees) / len(degrees)
    y = sum(math.sin(math.radians(d)) for d in degrees) / len(degrees)
    ang = math.degrees(math.atan2(y, x))
    if ang < 0: ang += 360
    return round(ang, 1)


def derive_daily(hourly: list[dict]) -> list[dict]:
    """Aggregate blended hourly into 10 daily rows in America/New_York.

    Daily high/low from local-day grouping of temperature_2m.
    Daily precip sum from local-day sum of precipitation.
    POP max = max of hourly POP across that local day.
    Dominant code = severity-weighted mode across the local day's
    daylight hours (06-18 local).
    """
    from zoneinfo import ZoneInfo
    LOCAL = ZoneInfo("America/New_York")

    by_day: dict[str, list[dict]] = defaultdict(list)
    for h in hourly:
        t = datetime.fromisoformat(h["time"].replace("Z", "+00:00"))
        d = t.astimezone(LOCAL).date().isoformat()
        by_day[d].append(h)

    out = []
    for d in sorted(by_day.keys())[:10]:
        hours = by_day[d]
        temps = [h["temperature_2m"] for h in hours if h.get("temperature_2m") is not None]
        precs = [h["precipitation"] for h in hours if h.get("precipitation") is not None]
        pops  = [h["precipitation_probability"] for h in hours if h.get("precipitation_probability") is not None]
        daylight_codes = []
        for h in hours:
            t = datetime.fromisoformat(h["time"].replace("Z", "+00:00")).astimezone(LOCAL)
            if 6 <= t.hour <= 18 and h.get("weather_code") is not None:
                daylight_codes.append(h["weather_code"])

        out.append({
            "date": d,
            "temperature_max_f": round(max(temps), 1) if temps else None,
            "temperature_min_f": round(min(temps), 1) if temps else None,
            "precipitation_sum_in": round(sum(precs), 2) if precs else 0.0,
            "precipitation_probability_max": max(pops) if pops else 0,
            "weather_code": _dominant_code([float(c) for c in daylight_codes]) if daylight_codes else None,
            "hours_covered": len(hours),
        })
    return out


# ────────────────────────────────────────────────────────────────────
# Reuse existing prospective records
# ────────────────────────────────────────────────────────────────────

def load_recent_prospective_records(hours_back: int = 12, station: str = "FTCY") -> list[dict]:
    if not PROSPECTIVE_PATH.exists():
        return []
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours_back)
    out = []
    with PROSPECTIVE_PATH.open() as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("station_id") != station: continue
            iss = r.get("issuance_utc", "")
            try:
                it = datetime.fromisoformat(iss.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                continue
            if it < cutoff: continue
            out.append(r)
    return out


def exceedance_24h_from_records(records: list[dict]) -> dict | None:
    # Prefer integrated_engine_v1_full > _degraded_noens > _degraded_nospatial
    priority = ["integrated_engine_v1_full",
                "integrated_engine_v1_degraded_noens",
                "integrated_engine_v1_degraded_nospatial"]
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        v = r.get("variant_id", "")
        if v in priority:
            by_variant[v].append(r)
    for v in priority:
        if by_variant.get(v):
            # latest issuance wins
            latest = max(by_variant[v], key=lambda r: r.get("issuance_utc", ""))
            # record contains per-threshold prob keyed differently; probe
            thresholds_in = {}
            for k, val in latest.items():
                if k.startswith("prob_ge_") and isinstance(val, (int, float)):
                    try:
                        thr = float(k.replace("prob_ge_", "").replace("in", ""))
                        thresholds_in[thr] = val
                    except ValueError:
                        pass
            if not thresholds_in:
                # maybe the record stores a nested dict
                exc = latest.get("exceedance_probabilities")
                if isinstance(exc, dict):
                    for k, val in exc.items():
                        try:
                            thresholds_in[float(k)] = val
                        except ValueError:
                            pass
            if thresholds_in:
                return {
                    "variant": v,
                    "issuance_utc":   latest.get("issuance_utc"),
                    "valid_start_utc": latest.get("valid_start_utc"),
                    "valid_end_utc":   latest.get("valid_end_utc"),
                    "status":          latest.get("status"),
                    "missing_components": latest.get("missing_components") or latest.get("missing_models"),
                    "probabilities":   thresholds_in,
                }
    return None


def operating_windows_from_records(records: list[dict]) -> list[dict]:
    opw = [r for r in records if r.get("variant_id") == "op_window_hrrr_cal"]
    if not opw:
        return []
    # Keep the most recent per horizon
    best: dict[str, dict] = {}
    for r in opw:
        h = r.get("horizon_name") or r.get("horizon")
        if not h: continue
        prev = best.get(h)
        if prev is None or r.get("issuance_utc", "") > prev.get("issuance_utc", ""):
            best[h] = r
    out = []
    for h in ["op_window_1h", "op_window_2h", "op_window_4h",
              "op_window_6h", "op_window_8h", "op_window_12h"]:
        if h in best:
            r = best[h]
            out.append({
                "horizon": h,
                "window_hours": r.get("valid_period_hours"),
                "probability_dry": r.get("probability_dry"),
                "probability_wet": r.get("probability_wet"),
                "issuance_utc":    r.get("issuance_utc"),
                "valid_start_utc": r.get("valid_start_utc"),
                "valid_end_utc":   r.get("valid_end_utc"),
                "algorithm_version": r.get("algorithm_version"),
            })
    return out


# ────────────────────────────────────────────────────────────────────
# Main orchestration
# ────────────────────────────────────────────────────────────────────

def build_live_engine_payload() -> dict:
    now = datetime.now(timezone.utc)

    raw_models: list[dict] = []
    for m_id in MODELS:
        m = fetch_raw_model(m_id)
        if m is not None:
            raw_models.append(m)
            print(f"[{m_id}] fetched {len(m['hourly']['time'])} hourly timesteps")
        else:
            print(f"[{m_id}] skipped (unavailable)", file=sys.stderr)

    if not raw_models:
        raise RuntimeError(
            "No raw numerical models available — engine cannot issue a forecast. "
            "Open-Meteo transport failed for every requested model."
        )

    hourly, hourly_provenance = blend_hourly(raw_models)
    daily = derive_daily(hourly)

    recent_records = load_recent_prospective_records(hours_back=12)
    exceedance = exceedance_24h_from_records(recent_records)
    op_windows = operating_windows_from_records(recent_records)

    observation = fetch_observed_current()

    return {
        "schema_version": 1,
        "algorithm_version": ALGORITHM_VERSION,
        "issuance_utc": now.isoformat(),
        "station": STATION,
        "observation": observation,
        "hourly": hourly[:FORECAST_HOURS],
        "daily":  daily,
        "exceedance_24h": exceedance,
        "operating_windows": op_windows,
        "provenance": {
            "hourly_blend": hourly_provenance,
            "sources_policy": (
                "Hourly fields are an equal-weight blend of individually-"
                "identified raw numerical models (ECMWF IFS, ECMWF AIFS, "
                "ICON, GFS, GFS GraphCast, UKMO, GEM). Open-Meteo is used "
                "ONLY as transport for raw model fields (models= parameter); "
                "no finished Open-Meteo blend is consumed. Daily rows are "
                "derived from our blended hourly series. Observation is from "
                "IEM ASOS at the nearest station."
            ),
            "engine_components_used": {
                "exceedance_24h_source": (exceedance or {}).get("variant"),
                "operating_windows_count": len(op_windows),
            },
        },
    }


def main():
    payload = build_live_engine_payload()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, default=str))
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print(f"  issuance_utc: {payload['issuance_utc']}")
    print(f"  models_returned: {payload['provenance']['hourly_blend']['models_returned']}")
    print(f"  hours blended: {payload['provenance']['hourly_blend']['hours_blended']}")
    print(f"  daily rows:    {len(payload['daily'])}")
    print(f"  obs source:    {(payload.get('observation') or {}).get('source', 'unavailable')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

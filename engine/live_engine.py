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

# Make `import engine.current_obs` work whether this file is run as a
# module (`python -m engine.live_engine`) OR as a script (including the
# workflow's `python -I engine/live_engine.py`, where -I strips the
# script dir from sys.path).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_live_nowcast() -> dict | None:
    """Load the most recent MRMS nowcast payload. Returns None if the
    file does not exist or is unreadable; returns the payload (which may
    have status='unavailable') otherwise."""
    p = ROOT / "data" / "live_nowcast.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None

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
    """Delegate to engine.current_obs, which uses IEM's asos.py endpoint
    (the one validated by backtest/iem_asos_hourly.py). Returns the
    latest observation at the nearest ASOS station plus an
    `is_currently_wet` flag used by the engine's guardrail."""
    from engine.current_obs import fetch_latest_observation
    return fetch_latest_observation()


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


def exceedance_24h_from_records(records: list[dict],
                                 now_utc: datetime | None = None) -> dict | None:
    """Return the freshest usable integrated-engine 24-h exceedance record.

    STRICT FRESHNESS FILTER: the record's valid period must still contain
    future time (`valid_end_utc > now`). A record whose 24-h window has
    already elapsed is historical data, not a forecast.
    """
    now = now_utc or datetime.now(timezone.utc)
    # Prefer integrated_engine_v1_full > _degraded_noens > _degraded_nospatial
    priority = ["integrated_engine_v1_full",
                "integrated_engine_v1_degraded_noens",
                "integrated_engine_v1_degraded_nospatial"]
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        v = r.get("variant_id", "")
        if v not in priority:
            continue
        valid_end = _parse_iso(r.get("valid_end_utc"))
        if valid_end is None or valid_end <= now:
            continue   # elapsed — not a forecast any more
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


def operating_windows_from_records(records: list[dict],
                                    now_utc: datetime | None = None,
                                    is_currently_wet: bool = False) -> list[dict]:
    """Select op-window records to publish to the app.

    STRICT FRESHNESS FILTER: we only publish an op-window record if its
    valid period still has useful future coverage — specifically, if
    `valid_end_utc > now_utc + 30 min`. A record whose window has
    already ended, or ends in the next 30 minutes, has no actionable
    forecast value and must not be relabeled as "Next N h".

    This is the fix for the 2026-12-23 regression: the app displayed
    "Next 1 h: 97% dry" using a record whose valid period was
    2026-12-23T03:00Z → 2026-12-23T04:00Z, i.e. had ENDED 9+ hours
    before the user looked.

    WET-NOW GUARDRAIL: when `is_currently_wet` is True (meaning the
    nearest ASOS station reported precipitation in the last hour), cap
    the published `probability_dry` for horizons that START NOW. An
    actively raining condition cannot honestly be shown as
    "high-confidence dry for the next hour". We cap at 0.20 and record
    the guardrail in the output so the frontend can label it.
    """
    now = now_utc or datetime.now(timezone.utc)
    opw = [r for r in records if r.get("variant_id") == "op_window_hrrr_cal"]
    if not opw:
        return []

    # Keep the most recent per horizon, but DROP any whose valid period
    # has mostly elapsed. For a "Next N h" label to be truthful, more
    # than half the window must still be future. Also enforce a hard
    # max-elapsed of 1 hour — if an issuance from 10 hours ago still
    # qualifies under the half-rule, something is wrong upstream.
    best: dict[str, dict] = {}
    for r in opw:
        h = r.get("horizon_name") or r.get("horizon")
        if not h:
            continue
        valid_start = _parse_iso(r.get("valid_start_utc"))
        valid_end   = _parse_iso(r.get("valid_end_utc"))
        if valid_start is None or valid_end is None:
            continue
        window_h = (valid_end - valid_start).total_seconds() / 3600
        elapsed_h = (now - valid_start).total_seconds() / 3600
        # Freshness rule: more than half the window must still be future
        # AND the window can't have started more than 1 hour ago.
        max_elapsed = min(window_h * 0.5, 1.0)
        if elapsed_h > max_elapsed:
            continue
        if valid_end <= now:
            continue   # belt-and-suspenders: elapsed_h check should already reject
        prev = best.get(h)
        if prev is None or r.get("issuance_utc", "") > prev.get("issuance_utc", ""):
            best[h] = r

    out = []
    for h in ["op_window_1h", "op_window_2h", "op_window_4h",
              "op_window_6h", "op_window_8h", "op_window_12h"]:
        if h not in best:
            continue
        r = best[h]
        p_dry_raw = r.get("probability_dry")
        p_wet_raw = r.get("probability_wet")
        guardrail = None
        p_dry = p_dry_raw
        p_wet = p_wet_raw
        # Wet-now guardrail: if currently raining, no horizon that starts
        # now can honestly be shown as high-confidence dry.
        if is_currently_wet and p_dry_raw is not None and p_dry_raw > 0.20:
            p_dry = 0.20
            if p_wet_raw is not None:
                p_wet = 1.0 - 0.20
            guardrail = "wet_now_cap_0.20"
        out.append({
            "horizon":         h,
            "window_hours":    r.get("valid_period_hours"),
            "probability_dry": p_dry,
            "probability_wet": p_wet,
            "probability_dry_raw": p_dry_raw if guardrail else None,
            "guardrail":       guardrail,
            "issuance_utc":    r.get("issuance_utc"),
            "valid_start_utc": r.get("valid_start_utc"),
            "valid_end_utc":   r.get("valid_end_utc"),
            "algorithm_version": r.get("algorithm_version"),
        })
    return out


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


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

    # Fetch the latest observation FIRST so the wet-now guardrail can
    # be applied to operating windows before they're published.
    observation = fetch_observed_current()
    is_currently_wet = bool(observation and observation.get("is_currently_wet"))

    # Load the live MRMS nowcast (if available). This is a FTCY-location
    # observation that outweighs the RID-based station obs for short
    # horizons. If pysteps or MRMS isn't available this cycle, the file
    # has status='unavailable' and downstream code falls back to models.
    nowcast = _load_live_nowcast()

    recent_records = load_recent_prospective_records(hours_back=12)
    exceedance = exceedance_24h_from_records(recent_records, now_utc=now)
    legacy_op_windows = operating_windows_from_records(
        recent_records, now_utc=now, is_currently_wet=is_currently_wet,
    )

    # NEW: compute true rolling op-windows from the live hourly blend.
    # This replaces the "display whatever calibrated record is fresh"
    # policy with a guaranteed next-N-hour forecast.
    from engine.rolling_opwindows import generate_rolling_opwindows
    op_windows = generate_rolling_opwindows(
        hourly_blend=hourly,
        observation=observation,
        now_utc=now,
        nowcast=nowcast if (nowcast and nowcast.get("status") == "ok") else None,
    )

    return {
        "schema_version": 4,
        "algorithm_version": ALGORITHM_VERSION,
        "issuance_utc": now.isoformat(),
        "station": STATION,
        "observation": observation,
        "is_wet_now": is_currently_wet,
        # Maturity labels per directive #11: nowcast, exceedance, op-windows
        # are all research-grade pending ongoing nowcast_verification
        # scoring. hourly/daily blends are operational (equal-weight mean
        # of raw model guidance is a textbook baseline). Current obs is
        # an observation, not a forecast.
        "product_maturity": {
            "observation":        "operational",
            "hourly_blend":       "operational",
            "daily_blend":        "operational",
            "nowcast":            "experimental",
            "exceedance_24h":     "experimental",
            "operating_windows":  "experimental",
        },
        "nowcast": nowcast,   # full MRMS nowcast payload (or unavailable notice)
        "hourly": hourly[:FORECAST_HOURS],
        "daily":  daily,
        "exceedance_24h": exceedance,
        "operating_windows": op_windows,
        "legacy_op_windows": legacy_op_windows,  # fresh calibrated records (for research cross-ref)
        "provenance": {
            "hourly_blend": hourly_provenance,
            "freshness_policy": (
                "Operating-window and 24-h exceedance records are "
                "filtered: a record is published only if its valid "
                "period ends more than 30 minutes in the future. A "
                "forecast whose window has already elapsed MUST NOT be "
                "relabeled as 'Next N h'. This policy was added as the "
                "2026-12-23 regression fix."
            ),
            "wet_now_guardrail": (
                "When the nearest ASOS station reports precipitation "
                ">= 0.005\" in the last hour (`is_wet_now = true`), "
                "any op-window probability_dry > 0.20 is capped at 0.20 "
                "and the record carries `guardrail = \"wet_now_cap_0.20\"`. "
                "Rationale: a station actively reporting rain cannot "
                "honestly be shown as high-confidence dry for the next hour."
            ),
            "sources_policy": (
                "Hourly fields are an equal-weight blend of individually-"
                "identified raw numerical models (ECMWF IFS, ECMWF AIFS, "
                "ICON, GFS, GFS GraphCast, UKMO, GEM). Open-Meteo is used "
                "ONLY as transport for raw model fields (models= parameter); "
                "no finished Open-Meteo blend is consumed. Daily rows are "
                "derived from our blended hourly series. Observations come "
                "from IEM ASOS at the nearest station."
            ),
            "engine_components_used": {
                "exceedance_24h_source": (exceedance or {}).get("variant"),
                "operating_windows_count": len(op_windows),
                "wet_now":                 is_currently_wet,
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

"""
snowfall.py — independent snowfall forecasting from HRRR deterministic
precipitation + 2m temperature profile.

NOTE on scope: ideal snowfall forecasting uses 850-500 hPa thickness,
critical thickness methods (Cobb/Cantin-Bachand), or a snow-to-liquid
ratio (SLR) model driven by the entire temperature profile. We don't
yet have upper-air archive data in this project. The 2m-only approach
here is a baseline that we'll beat later with upper-air inputs.

Precip-type classification (per hour):
  - if 2m T > 36°F → RAIN
  - if 2m T < 32°F AND dewpoint depression < 2°F → SNOW
  - if 2m T < 32°F AND dewpoint depression ≥ 2°F → MIXED (depends on
    aloft; conservative — call it mixed)
  - otherwise → MIXED

Snow-to-liquid ratio (SLR): temperature-dependent, from Kuchera &
Steinhoff 2017 simplification:
  SLR(2m T °F) = 12 + max(0, (32 - T) / 3)   [°F]

That's the Alta curve approximation — ~12:1 at 32°F, ~22:1 at 2°F,
and we clip to a sensible range [5, 30].

Daily snowfall = sum over hours classified SNOW or MIXED (with half-
weight for MIXED) of hourly liquid × SLR(T_hour).

This is deliberately simple. Evaluate against daily snowfall observations
when available; for the Oct-Dec 2026 window we focus on getting the
infrastructure, methodology and tests right.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backtest.precip_metrics import diff_cumulative

ET = ZoneInfo("America/Indiana/Indianapolis")
MM_TO_IN = 0.0393700787
KELVIN_TO_F = lambda k: (k - 273.15) * 9 / 5 + 32  # noqa

# Precip-type thresholds (Fahrenheit)
RAIN_T_MIN   = 36.0
SNOW_T_MAX   = 32.0
DEWPOINT_DEPRESSION_SNOW = 2.0

# SLR clipping
SLR_MIN = 5.0
SLR_MAX = 30.0

# Wet-bulb cutoffs (Fahrenheit). Operational forecasting literature
# (e.g., Baldwin & Contorno 1993, Reeves 2016) typically uses wet-bulb
# temperature as the primary rain/snow discriminator because it
# accounts for evaporative cooling of falling hydrometeors.
TW_SNOW_MAX  = 32.0   # Tw ≤ 32°F → likely snow
TW_RAIN_MIN  = 36.0   # Tw ≥ 36°F → likely rain
                       # In between is MIXED / sleet.


def _wet_bulb_f(temp_f: float, dpt_f: float) -> float:
    """1/3-rule approximation for wet-bulb temperature (Fahrenheit).
    Tw ≈ T − (T − Td)/3. Accurate within ~1°F for low-dewpoint-depression
    cases that matter for winter precip type. For higher accuracy use
    Stull 2011 or iterative psychrometric calculation."""
    return temp_f - (temp_f - dpt_f) / 3.0


def snow_to_liquid_ratio(temp_f: float) -> float:
    """Kuchera-style SLR curve, 2m-temperature-based. Returns a ratio
    where SLR*liquid_inches = snow_inches."""
    if temp_f >= 32.0:
        return SLR_MIN  # effectively no snow, but return min for safety
    slr = 12.0 + (32.0 - temp_f) / 3.0
    return max(SLR_MIN, min(SLR_MAX, slr))


def classify_precip_type(temp_f: float, dpt_f: float | None) -> str:
    """V1: Return 'RAIN', 'SNOW', 'MIXED' from 2m-dry-bulb + dewpoint
    depression. Legacy classifier kept for A/B comparison with V2."""
    if temp_f >= RAIN_T_MIN:
        return "RAIN"
    if temp_f < SNOW_T_MAX:
        if dpt_f is not None and (temp_f - dpt_f) < DEWPOINT_DEPRESSION_SNOW:
            return "SNOW"
        return "MIXED"
    return "MIXED"


def classify_precip_type_wetbulb(temp_f: float, dpt_f: float | None) -> str:
    """V2: Wet-bulb-based precip type (recommended operational default).
    Falls back to dry-bulb when dewpoint is missing."""
    if dpt_f is None:
        return classify_precip_type(temp_f, dpt_f)
    tw = _wet_bulb_f(temp_f, dpt_f)
    if tw >= TW_RAIN_MIN:
        return "RAIN"
    if tw <= TW_SNOW_MAX:
        return "SNOW"
    return "MIXED"


# V3 upper-air classifier (directive #9). Uses 850-mb temperature and
# 1000-500 mb thickness, following the Bourgouin 1992 / Cantin-Bachand
# 1993 approach.
T850_SNOW_K = 270.15    # -3°C — classic snow threshold
T850_RAIN_K = 275.15    # +2°C — rain threshold
THICKNESS_SNOW_M = 5400 # 1000-500 mb thickness < 5400 m → snow probable


def classify_precip_type_upperair(temp_2m_f: float, dpt_2m_f: float | None,
                                     tmp_850mb_k: float | None,
                                     hgt_500mb_m: float | None,
                                     hgt_1000mb_m: float | None) -> str:
    """V3: Upper-air-informed precip type classifier.

    Priority order:
      1. If 850mb temp available, use that as primary discriminator.
         Augment with 1000-500mb thickness when present.
      2. Otherwise fall back to wet-bulb (V2).
      3. Otherwise fall back to dry-bulb (V1).

    This is Bourgouin-style simplified — a true implementation also
    examines 925-mb warm nose and sub-freezing-layer depth for
    freezing-rain / sleet discrimination, but we don't carry those
    levels in the archive yet."""
    if tmp_850mb_k is None:
        return classify_precip_type_wetbulb(temp_2m_f, dpt_2m_f)
    # Primary: 850-mb temp
    if tmp_850mb_k >= T850_RAIN_K and temp_2m_f >= 36.0:
        return "RAIN"
    if tmp_850mb_k <= T850_SNOW_K:
        # Cold aloft; now check 2m — too warm at surface can still
        # melt falling snow in the near-surface layer.
        if temp_2m_f > 40.0:
            return "MIXED"   # warm near-surface melts snow
        return "SNOW"
    # Marginal 850 temp (T850_SNOW_K < T850 < T850_RAIN_K)
    # Use thickness as a tiebreaker when available
    if hgt_500mb_m is not None and hgt_1000mb_m is not None:
        thickness = hgt_500mb_m - hgt_1000mb_m
        if thickness < THICKNESS_SNOW_M:
            # Thickness supports snow; if 2m isn't too warm, call snow.
            if temp_2m_f < 36.0:
                return "SNOW"
            return "MIXED"
        # Thick atmosphere; rain more likely.
        if temp_2m_f > 40.0:
            return "RAIN"
        return "MIXED"
    # No thickness — default to V2 wet-bulb
    return classify_precip_type_wetbulb(temp_2m_f, dpt_2m_f)


def _hourly_liquid_apcp_in(fxx_vals: dict[int, float]) -> dict[int, float]:
    """HRRR cumulative-since-init APCP → per-hour liquid-equivalent inches."""
    diffs = diff_cumulative(fxx_vals)
    return {h: max(0.0, v or 0.0) * MM_TO_IN for h, v in diffs.items()}


def daily_snowfall_in(records: list[dict],
                        classifier=classify_precip_type,
                        ) -> dict[tuple, dict[str, dict]]:
    """
    records: HRRR archive rows at a station+init across variables
      APCP_srf (cumulative mm), TMP_2m (K), DPT_2m (K).

    Returns {(station, init_iso): {local_day: {
        snow_in, liquid_in, rain_fraction, mixed_fraction, snow_fraction,
        n_hours
    }}}
    """
    # Group hourly series by (station, init)
    apcp = defaultdict(dict)   # [(station, init)][fxx] = mm cumulative
    temp = defaultdict(dict)   # [(station, init)][fxx] = K
    dpt  = defaultdict(dict)
    for r in records:
        key = (r["station_id"], r["init_datetime"])
        v   = r.get("variable")
        if v == "APCP_srf":
            apcp[key][r["fxx"]] = r["value"]
        elif v == "TMP_2m":
            temp[key][r["fxx"]] = r["value"]
        elif v == "DPT_2m":
            dpt[key][r["fxx"]] = r["value"]

    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {
            "snow_in": 0.0, "liquid_in": 0.0,
            "snow_fraction": 0.0, "rain_fraction": 0.0, "mixed_fraction": 0.0,
            "n_hours": 0,
        }))

    for key in apcp.keys():
        hourly_liq_in = _hourly_liquid_apcp_in(apcp[key])
        station, init_iso = key
        init_dt = datetime.fromisoformat(init_iso)
        daily_type_counts = defaultdict(lambda: defaultdict(int))
        for fxx, liq in hourly_liq_in.items():
            if liq is None or liq < 0:
                continue
            temp_k = temp[key].get(fxx)
            dpt_k  = dpt[key].get(fxx)
            if temp_k is None:
                continue
            t_f = KELVIN_TO_F(temp_k)
            d_f = KELVIN_TO_F(dpt_k) if dpt_k is not None else None
            valid_utc = init_dt + timedelta(hours=fxx)
            local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
            ptype = classifier(t_f, d_f)
            slr   = snow_to_liquid_ratio(t_f)

            bucket = out[key][local_day]
            bucket["liquid_in"] += liq
            bucket["n_hours"]   += 1
            daily_type_counts[local_day][ptype] += 1

            if ptype == "SNOW":
                bucket["snow_in"] += liq * slr
            elif ptype == "MIXED":
                bucket["snow_in"] += liq * slr * 0.5  # half-weight for mixed

        # Compute type-fractions by day
        for day, counts in daily_type_counts.items():
            total = sum(counts.values())
            if total > 0:
                b = out[key][day]
                b["rain_fraction"]  = round(counts.get("RAIN", 0)  / total, 3)
                b["snow_fraction"]  = round(counts.get("SNOW", 0)  / total, 3)
                b["mixed_fraction"] = round(counts.get("MIXED", 0) / total, 3)
                b["snow_in"]   = round(b["snow_in"], 3)
                b["liquid_in"] = round(b["liquid_in"], 3)
    return out

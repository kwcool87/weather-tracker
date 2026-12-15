"""
storm_type.py — rule-based classification of each precipitation day
into one of six storm regimes based on HRRR forecast-time atmospheric
variables available in our archive.

Limitations: we only have point-location time series (CAPE, PWAT, wind,
dewpoint, temperature). We cannot measure precipitation spatial
extent directly. The "isolated convective vs organized convective"
distinction is therefore weak — we use wind magnitude as a crude
proxy for shear/organization.

Storm regimes:

  WINTER       : 2m Tmean < 34°F (precipitation is likely frozen/mixed)
  TROPICAL     : PWAT_max > 50 mm AND CAPE_max > 500 J/kg
                 (deep moisture + convective potential)
  ORG_CONVECT  : CAPE_max > 1500 J/kg AND wind_max > 8 m/s
                 (unstable + strong flow = MCS/squall line)
  ISOL_CONVECT : CAPE_max > 1000 J/kg AND wind_max <= 8 m/s
                 (pop-up thunderstorms in weak flow)
  FRONTAL      : wind_max > 10 m/s AND temp_range > 15°F
                 (sharp temperature gradient + strong flow)
  STRATIFORM   : default (everything else — widespread light rain)

Thresholds are tunable; encoded here as module constants. They
represent typical midwest/eastern-US dividing lines from the
operational nowcasting literature.

This module is a HYPOTHESIS to be tested, not a validated classifier.
Per the directive, we DEFER adopting storm-type-specific forecasting
until we have measured that classification improves verification.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import math

ET = ZoneInfo("America/Indiana/Indianapolis")
KELVIN_TO_F = lambda k: (k - 273.15) * 9 / 5 + 32  # noqa

# Thresholds
WINTER_TMEAN_F   = 34.0
TROPICAL_PWAT_MM = 50.0
TROPICAL_CAPE    = 500.0
ORG_CONVECT_CAPE = 1500.0
ORG_CONVECT_WIND = 8.0
ISOL_CONVECT_CAPE = 1000.0
FRONTAL_WIND     = 10.0
FRONTAL_TRANGE_F = 15.0


def classify_regime(stats: dict) -> str:
    """
    stats fields expected:
      temp_mean_f, temp_max_f, temp_min_f
      pwat_max_mm, cape_max
      wind_max

    Any missing field falls back to stratiform.
    """
    tm = stats.get("temp_mean_f")
    if tm is None:
        return "STRATIFORM"
    if tm < WINTER_TMEAN_F:
        return "WINTER"

    pwat = stats.get("pwat_max_mm", 0.0)
    cape = stats.get("cape_max", 0.0)
    wind = stats.get("wind_max", 0.0)
    trange = (stats.get("temp_max_f", tm) - stats.get("temp_min_f", tm))

    if pwat > TROPICAL_PWAT_MM and cape > TROPICAL_CAPE:
        return "TROPICAL"

    if cape > ORG_CONVECT_CAPE and wind > ORG_CONVECT_WIND:
        return "ORG_CONVECT"

    if cape > ISOL_CONVECT_CAPE and wind <= ORG_CONVECT_WIND:
        return "ISOL_CONVECT"

    if wind > FRONTAL_WIND and trange > FRONTAL_TRANGE_F:
        return "FRONTAL"

    return "STRATIFORM"


def _hrrr_daily_atmo_stats(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    Compute per-(station, init) daily atmospheric summaries for storm-type
    classification. Returns
      {(station, init_iso): {local_day: stats_dict}}
    where stats_dict has temp_{mean,max,min}_f, pwat_max_mm, cape_max, wind_max.

    All stats are from HRRR forecast-time variables. Hours assigned to
    local-ET calendar day of valid_time.
    """
    # Group hourly values by (station, init, local_day, variable)
    hourly: dict[tuple, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))
    # UV magnitudes keyed by (station, init, local_day, fxx)
    u_vals: dict[tuple, float] = {}
    v_vals: dict[tuple, float] = {}
    for r in records:
        v = r.get("variable")
        if v not in ("TMP_2m", "CAPE_srf", "PWAT_atm",
                     "UGRD_10m", "VGRD_10m"):
            continue
        init_iso = r["init_datetime"]
        station  = r["station_id"]
        fxx      = r["fxx"]
        init_dt  = datetime.fromisoformat(init_iso)
        valid_utc = init_dt + timedelta(hours=fxx)
        local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
        key = (station, init_iso, local_day)

        if v == "UGRD_10m":
            u_vals[(station, init_iso, local_day, fxx)] = r["value"]
        elif v == "VGRD_10m":
            v_vals[(station, init_iso, local_day, fxx)] = r["value"]
        elif v == "TMP_2m":
            hourly[key]["TMP"].append(KELVIN_TO_F(r["value"]))
        elif v == "PWAT_atm":
            hourly[key]["PWAT"].append(r["value"])  # kg/m² == mm
        elif v == "CAPE_srf":
            hourly[key]["CAPE"].append(r["value"])

    # Compose wind magnitudes
    for k_u, u in u_vals.items():
        v = v_vals.get(k_u)
        if v is None:
            continue
        station, init_iso, local_day, _fxx = k_u
        hourly[(station, init_iso, local_day)]["WIND"].append(math.sqrt(u * u + v * v))

    out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for (station, init_iso, local_day), by_var in hourly.items():
        temps = by_var.get("TMP", [])
        if not temps:
            continue
        stats = {
            "temp_mean_f": sum(temps) / len(temps),
            "temp_max_f":  max(temps),
            "temp_min_f":  min(temps),
            "pwat_max_mm": max(by_var["PWAT"]) if by_var.get("PWAT") else 0.0,
            "cape_max":    max(by_var["CAPE"]) if by_var.get("CAPE") else 0.0,
            "wind_max":    max(by_var["WIND"]) if by_var.get("WIND") else 0.0,
        }
        stats["regime"] = classify_regime(stats)
        out[(station, init_iso)][local_day] = stats
    return out

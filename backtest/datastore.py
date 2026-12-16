"""
datastore.py — compact persistence for historical forecast samples.

Design goal: do not carry terabytes of raw GRIB2 around. For each point
value we extract, we persist a small record (station, model, init, lead,
variable, value, units, grid coords) in an append-only JSONL file keyed
by `backtest/data/<model>/<year-month>.jsonl`.

Schema (one JSON object per line):

  {
    "station_id":    "FTCY",
    "model":         "hrrr",
    "init_datetime": "2026-12-05T12:00:00+00:00",
    "fxx":           24,
    "valid_datetime":"2026-12-06T12:00:00+00:00",
    "variable":      "TMP_2m",             # standardised short name
    "value":         284.66,               # raw model units (K for temp)
    "units":         "K",
    "grid_lat":      39.9456,
    "grid_lon":      -84.9435,
    "distance_km":   0.33,                 # from requested point
    "source_idx":    "71:...TMP:2 m...",   # provenance
    "retrieved_at":  "2026-12-14T13:38:08+00:00",
  }

A separate data/<model>/_schema.json records the exact mapping between
our standardised variable names and the GRIB2 idx entries we actually
fetched, so a later reader can reconstruct the source without re-parsing.

Idempotency: records are keyed by (station_id, model, init_datetime,
fxx, variable). A loader that de-duplicates on that key sees a repeat
run as a no-op. No overwriting of history — later writes are added at
the end, and readers take the last occurrence.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"

# Standardised variable names used throughout the backtest layer. The
# idx strings differ by model (GFS uses :TMP:2 m above ground:, HRRR
# the same spelling, NBM slightly different in some messages) — we
# standardise so downstream code never branches on idx text.
#
# `plausible_range` is used by acquisition integrity checks. Any value
# outside the physical range flags the fetch as corrupt (we've seen
# idx-offset arithmetic errors silently return garbage before).
STANDARD_VARIABLES = {
    "TMP_2m": {
        "idx_var": "TMP", "idx_level": "2 m above ground",
        "units": "K", "description": "2-metre air temperature",
        "plausible_range": (200.0, 330.0),       # -73°C to +57°C
    },
    "DPT_2m": {
        "idx_var": "DPT", "idx_level": "2 m above ground",
        "units": "K", "description": "2-metre dew point",
        "plausible_range": (180.0, 310.0),
    },
    "UGRD_10m": {
        "idx_var": "UGRD", "idx_level": "10 m above ground",
        "units": "m/s", "description": "10-m east-west wind",
        "plausible_range": (-80.0, 80.0),
    },
    "VGRD_10m": {
        "idx_var": "VGRD", "idx_level": "10 m above ground",
        "units": "m/s", "description": "10-m north-south wind",
        "plausible_range": (-80.0, 80.0),
    },
    "PWAT_atm": {
        "idx_var": "PWAT", "idx_level": "entire atmosphere (considered as a single layer)",
        "units": "kg/m^2", "description": "precipitable water (total column)",
        "plausible_range": (0.0, 100.0),
    },
    "CAPE_srf": {
        "idx_var": "CAPE", "idx_level": "surface",
        "units": "J/kg", "description": "surface-based CAPE",
        "plausible_range": (0.0, 8000.0),
    },
    "TCDC_atm": {
        "idx_var": "TCDC", "idx_level": "entire atmosphere",
        "units": "%", "description": "total cloud cover",
        "plausible_range": (0.0, 100.0),
    },
    # Upper-air temperatures for directive #9 snowfall research.
    # 850 mb is the classic "snow-level" discriminator (Baldwin &
    # Contorno 1993). 1000-500 mb thickness < 5400 m is the
    # Cantin-Bachand snow threshold.
    "TMP_850mb": {
        "idx_var": "TMP", "idx_level": "850 mb",
        "units": "K", "description": "850-mb air temperature",
        "plausible_range": (200.0, 320.0),
    },
    "TMP_700mb": {
        "idx_var": "TMP", "idx_level": "700 mb",
        "units": "K", "description": "700-mb air temperature",
        "plausible_range": (200.0, 310.0),
    },
    "HGT_1000mb": {
        "idx_var": "HGT", "idx_level": "1000 mb",
        "units": "gpm", "description": "1000-mb geopotential height",
        "plausible_range": (-500.0, 500.0),
    },
    "HGT_500mb": {
        "idx_var": "HGT", "idx_level": "500 mb",
        "units": "gpm", "description": "500-mb geopotential height",
        "plausible_range": (4500.0, 6500.0),
    },
    # Precipitation accumulation is handled specially: HRRR stores a
    # cumulative APCP since model init; GFS stores step-range values.
    # Store the raw value as-fetched; aggregation is a downstream step.
    "APCP_srf": {
        "idx_var": "APCP", "idx_level": "surface",
        "units": "kg/m^2",
        "description": "accumulated precipitation (model-specific accumulation window)",
        "plausible_range": (0.0, 500.0),
    },
}


def plausible(variable: str, value: float) -> bool:
    """Return True if `value` is within the declared plausible_range."""
    spec = STANDARD_VARIABLES.get(variable)
    if not spec or value is None:
        return False
    lo, hi = spec["plausible_range"]
    return lo <= value <= hi


def _month_key(iso_datetime: str) -> str:
    """Return YYYY-MM for grouping JSONL files."""
    return iso_datetime[:7]


def _km_from_deg2(d2: float, lat_deg: float) -> float:
    """Rough deg² → km distance at a given latitude (meridian ~111 km/deg,
    parallel shrinks as cos(lat))."""
    lat_rad = math.radians(lat_deg)
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * math.cos(lat_rad)
    # d2 is (dlat² + dlon²) in deg²; convert each axis separately. Without
    # the per-axis components we approximate by sqrt(d2) × mean km/deg.
    mean_km = 0.5 * (km_per_deg_lat + km_per_deg_lon)
    return round(math.sqrt(max(0.0, d2)) * mean_km, 2)


def jsonl_path(model: str, iso_datetime: str) -> Path:
    month = _month_key(iso_datetime)
    p = DATA_ROOT / model / f"{month}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_records(records: Iterable[dict]) -> int:
    """Append already-shaped records to the right monthly JSONL."""
    count = 0
    by_file: dict[Path, list[dict]] = {}
    for r in records:
        p = jsonl_path(r["model"], r["init_datetime"])
        by_file.setdefault(p, []).append(r)
    for p, rs in by_file.items():
        with open(p, "a") as fp:
            for r in rs:
                fp.write(json.dumps(r) + "\n")
                count += 1
    return count


def shape_for_store(raw_rows: list[dict], variable: str) -> list[dict]:
    """
    Convert archive_fetch / multi_point output rows into the compact
    datastore schema. `variable` must be a key in STANDARD_VARIABLES.
    """
    meta = STANDARD_VARIABLES[variable]
    out = []
    for r in raw_rows:
        out.append({
            "station_id":     r["station_id"],
            "model":          r["model"],
            "init_datetime":  r["init_datetime"],
            "fxx":            r["fxx"],
            "valid_datetime": r["valid_datetime"],
            "variable":       variable,
            "value":          r["value"],
            "units":          meta["units"],
            "grid_lat":       r["grid_lat"],
            "grid_lon":       r["grid_lon"],
            "distance_km":    _km_from_deg2(r["distance_deg2"], r["grid_lat"]),
            "source_idx":     r["idx_line"].rstrip(),
            "retrieved_at":   r["retrieved_at"],
        })
    return out


def write_schema_file(model: str) -> None:
    """Write/refresh the schema sidecar so a later reader knows the mapping."""
    p = DATA_ROOT / model / "_schema.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "model":            model,
        "standard_variables": STANDARD_VARIABLES,
        "schema_generated_at": datetime.now(timezone.utc).isoformat(),
        "notes": [
            "Each JSONL line is one observation of (station, init, fxx, variable).",
            "Deduplicate on (station_id, model, init_datetime, fxx, variable); "
            "later writes win.",
            "Units are raw-model: Kelvin for temperature, kg/m² for precip "
            "accumulation. Convert at analysis time, not at persistence time, "
            "so the archive stays close to the source.",
        ],
    }
    p.write_text(json.dumps(doc, indent=2))


def read_dedup(model: str, month: str) -> list[dict]:
    """Read a month's JSONL, keeping only the LAST occurrence per key."""
    p = jsonl_path(model, f"{month}-01T00:00:00+00:00")
    if not p.exists():
        return []
    keyed: dict[tuple, dict] = {}
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        k = (r["station_id"], r["model"], r["init_datetime"], r["fxx"], r["variable"])
        keyed[k] = r
    return list(keyed.values())


def existing_keys(model: str, year_month: str | None = None) -> set[tuple]:
    """
    Return the set of (station_id, model, init_datetime, fxx, variable)
    tuples already present in this model's JSONL store. Used by the
    acquisition driver to skip work that's already done (resumability).

    year_month: restrict to a single YYYY-MM month; None scans all.
    """
    model_dir = DATA_ROOT / model
    if not model_dir.exists():
        return set()
    files = sorted(model_dir.glob("*.jsonl"))
    if year_month:
        files = [f for f in files if f.stem == year_month]
    keys = set()
    for p in files:
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((
                r.get("station_id"), r.get("model"),
                r.get("init_datetime"), r.get("fxx"), r.get("variable"),
            ))
    return keys

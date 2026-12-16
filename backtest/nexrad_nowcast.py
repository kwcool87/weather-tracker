"""
nexrad_nowcast.py — radar-motion extrapolation nowcasting pilot
using pysteps on MRMS reflectivity composite data.

Directive #4: "Begin actual NEXRAD acquisition and a limited geographic
radar-nowcasting pilot. Use established radar processing and
motion-extrapolation libraries where appropriate."

Approach:
  1. Acquire MRMS Reflectivity_Composite (or SeamlessHSR) from
     noaa-mrms-pds for a pilot window covering our IN/OH stations.
  2. Stack the past 3-4 time frames (every ~5 min).
  3. Use pysteps.motion.dense_lucaskanade to estimate motion vectors.
  4. Extrapolate forward via pysteps.nowcasts.extrapolation for 30m,
     1h, 2h, 3h horizons.
  5. Extract station-point reflectivity → Z-R conversion → precip rate.
  6. Compare against IEM gauge hourly precip.

For this initial pilot:
  - Keep infrastructure separate from the main pipeline; this is a
    feasibility test, not yet production.
  - Document pysteps dependency requirement.
  - Start with a limited geographic bounding box around
    (39N, 85W) ± 2° covering IND, DAY, CMH, SPI, FTCY.

MRMS key structure (common in noaa-mrms-pds, same bucket, different
product):
  CONUS/MergedReflectivityQCComposite/YYYYMMDD/
    MRMS_MergedReflectivityQCComposite_00.50_YYYYMMDD-HHMMSS.grib2.gz

Since noaa-mrms-pds retention was ~45 days when we tested in PR #69,
the pilot has to run against recent data.

This module provides the structural framework. Actual pysteps
integration requires:
  pip install pysteps pyproj rasterio
On the GitHub Actions runner. Added as workflow step.
"""

from __future__ import annotations

import gzip
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Pilot geographic bounding box around Indiana/Ohio stations
BBOX = {
    "lat_min":  38.0,
    "lat_max":  42.0,
    "lon_min": -91.0,   # reach SPI (KSPI at ~-89.7)
    "lon_max": -82.0,
}

STATION_COORDS = {
    "IND":  (39.72, -86.29),
    "CMH":  (39.99, -82.89),
    "DAY":  (39.90, -84.22),
    "SPI":  (39.84, -89.68),
    "FTCY": (39.95, -84.94),
}

# MRMS Reflectivity composite product path on noaa-mrms-pds
# Probe (PR #95, 2026-12-16) confirmed: bucket noaa-mrms-pds carries
# this product under prefix CONUS/MergedReflectivityQCComposite_00.50/
# (elevation suffix is part of the directory name AND the filename).
# Files appear at irregular ~2-min cadence, not fixed minute boundaries
# (e.g., HH:MM:39, HH:MM:38, HH:MM:40), so exact key templating fails;
# list-and-pick-nearest is required.
REFLECTIVITY_PRODUCT = "MergedReflectivityQCComposite_00.50"
REFLECTIVITY_KEY_TEMPLATE = (
    "CONUS/{product}/{yyyymmdd}/"
    "MRMS_{product}_{yyyymmdd}-{hhmmss}.grib2.gz"
)
REFLECTIVITY_PREFIX_TEMPLATE = "CONUS/{product}/{yyyymmdd}/"
REFLECTIVITY_FILE_PREFIX = "MRMS_{product}_"

# NEXRAD Level II alternative on noaa-nexrad-level2
NEXRAD_LEVEL2_BUCKET = "noaa-nexrad-level2"

# Z-R relationship (Marshall-Palmer): Z = a * R^b
# Convert reflectivity (dBZ) to rain rate (mm/h):
#   R = ((10^(Z/10)) / a)^(1/b)
# With a=200, b=1.6 (Marshall-Palmer, convective modified)
ZR_A = 200.0
ZR_B = 1.6


def dbz_to_rate_mm_h(dbz: float) -> float:
    """Convert reflectivity (dBZ) to rain rate (mm/h) using Marshall-Palmer Z-R."""
    if dbz <= 0:
        return 0.0
    z = 10 ** (dbz / 10.0)
    return (z / ZR_A) ** (1.0 / ZR_B)


def mrms_reflectivity_key(end_utc: datetime) -> str:
    """S3 key for MRMS Reflectivity Composite at this exact timestamp.
    Note: MRMS files are published at irregular ~2min cadence, so an
    exact-timestamp key rarely resolves. Use list_reflectivity_keys()
    and pick_nearest_key() for actual retrieval."""
    return REFLECTIVITY_KEY_TEMPLATE.format(
        product=REFLECTIVITY_PRODUCT,
        yyyymmdd=end_utc.strftime("%Y%m%d"),
        hhmmss=end_utc.strftime("%H%M%S"),
    )


def mrms_reflectivity_prefix(d: datetime) -> str:
    """S3 prefix (date directory) for MRMS reflectivity on this UTC day."""
    return REFLECTIVITY_PREFIX_TEMPLATE.format(
        product=REFLECTIVITY_PRODUCT,
        yyyymmdd=d.strftime("%Y%m%d"),
    )


def parse_mrms_key_timestamp(key: str) -> datetime | None:
    """Extract UTC datetime from an MRMS reflectivity key, e.g.
    CONUS/.../MRMS_MergedReflectivityQCComposite_00.50_20261215-123045.grib2.gz
    → 2026-12-15 12:30:45 UTC. Returns None if parsing fails."""
    try:
        stem = key.rsplit("/", 1)[-1]
        # ...MRMS_<product>_YYYYMMDD-HHMMSS.grib2.gz
        base = stem.removesuffix(".grib2.gz")
        tail = base.rsplit("_", 1)[-1]   # YYYYMMDD-HHMMSS
        return datetime.strptime(tail, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def pick_nearest_key(keys_with_ts: list[tuple[str, datetime]],
                      target: datetime,
                      max_slack_seconds: int = 300) -> str | None:
    """From a list of (key, ts) pairs, return the key whose timestamp is
    closest to `target` within max_slack_seconds. Returns None if nothing
    fits."""
    if not keys_with_ts:
        return None
    best_key, best_diff = None, None
    for key, ts in keys_with_ts:
        diff = abs((ts - target).total_seconds())
        if diff > max_slack_seconds:
            continue
        if best_diff is None or diff < best_diff:
            best_key = key
            best_diff = diff
    return best_key


def check_pysteps_available() -> dict:
    """Probe environment for required radar-processing libraries.
    Returns a status dict suitable for inclusion in run manifest."""
    status = {}
    for lib in ("pysteps", "pyproj", "xarray", "cfgrib", "numpy"):
        try:
            mod = __import__(lib)
            status[lib] = {"available": True, "version": getattr(mod, "__version__", "unknown")}
        except ImportError as e:
            status[lib] = {"available": False, "error": str(e)}
    return status


def list_bbox_subset_points(bbox: dict, resolution_deg: float = 0.01
                             ) -> list[tuple[float, float]]:
    """Return list of (lat, lon) grid points at a given resolution
    inside the pilot bounding box."""
    points = []
    lat = bbox["lat_min"]
    while lat <= bbox["lat_max"]:
        lon = bbox["lon_min"]
        while lon <= bbox["lon_max"]:
            points.append((round(lat, 4), round(lon, 4)))
            lon += resolution_deg
        lat += resolution_deg
    return points


def summarize_coverage() -> dict:
    """Snapshot of what this module can do with the current environment."""
    return {
        "pysteps_env":      check_pysteps_available(),
        "bbox":             BBOX,
        "stations":         STATION_COORDS,
        "zr_coeffs":        {"a": ZR_A, "b": ZR_B},
        "reflectivity_key_template": REFLECTIVITY_KEY_TEMPLATE,
    }


if __name__ == "__main__":
    status = summarize_coverage()
    print(json.dumps(status, indent=2, default=str))
    print(f"\npysteps available: {status['pysteps_env'].get('pysteps', {}).get('available')}")
    print(f"pyproj available: {status['pysteps_env'].get('pyproj', {}).get('available')}")
    print(f"\nNext: install pysteps in the workflow, acquire recent MRMS "
          f"reflectivity hour, extrapolate, compare to IEM gauge.")

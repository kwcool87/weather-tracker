"""
archive_fetch.py — byte-range GRIB2 extraction from NOAA Open Data on AWS.

Pilot scope: pull a single variable at a single forecast hour out of the
HRRR / GFS / NBM archive, parse with cfgrib, and return the value at our
point location.

Why byte-range: a GFS file is ~540 MB; a single message (e.g. TMP:2 m)
is a few MB. Fetching the whole file to disk for every variable we want
is infeasible. Each GRIB2 object has a sibling `.idx` file that lists
every message's byte offset — we use that to compute the slice.

Values returned are tagged with every piece of provenance needed for
reproducible backtests: bucket + key, idx line, byte range, variable,
level, forecast window, model init cycle, local target date, lat/lon,
and the retrieval timestamp.

Local cache: slices are stored under backtest/cache/ keyed by the full
S3 key + byte range. Idempotent — a repeat fetch is a disk read.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import boto3
from botocore import UNSIGNED
from botocore.config import Config

# Only import cfgrib lazily — grib parse is only needed when we actually
# extract a value from a byte range.

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

_s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))


# ───── model registry ───────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelArchive:
    name: str
    bucket: str
    key_template: str    # params: yyyymmdd, cycle, fxx
    idx_suffix: str      # usually ".idx"
    cycles: tuple        # hours UTC at which runs are issued


HRRR = ModelArchive(
    name="hrrr",
    bucket="noaa-hrrr-bdp-pds",
    key_template="hrrr.{yyyymmdd}/conus/hrrr.t{cycle:02d}z.wrfsfcf{fxx:02d}.grib2",
    idx_suffix=".idx",
    cycles=tuple(range(0, 24)),       # hourly
)

GFS = ModelArchive(
    name="gfs",
    bucket="noaa-gfs-bdp-pds",
    key_template="gfs.{yyyymmdd}/{cycle:02d}/atmos/gfs.t{cycle:02d}z.pgrb2.0p25.f{fxx:03d}",
    idx_suffix=".idx",
    cycles=(0, 6, 12, 18),
)

NBM = ModelArchive(
    name="nbm",
    bucket="noaa-nbm-grib2-pds",
    key_template="blend.{yyyymmdd}/{cycle:02d}/core/blend.t{cycle:02d}z.core.f{fxx:03d}.co.grib2",
    idx_suffix=".idx",
    cycles=tuple(range(0, 24)),
)


# GEFS ensemble mean — a single stream per cycle covering fxx 0-240 at
# 0.5 degree resolution. For per-member access, use GEFS_MEMBER with
# a `member` kwarg in the key format call.
GEFS_MEAN = ModelArchive(
    name="gefs_mean",
    bucket="noaa-gefs-pds",
    key_template="gefs.{yyyymmdd}/{cycle:02d}/atmos/pgrb2ap5/geavg.t{cycle:02d}z.pgrb2a.0p50.f{fxx:03d}",
    idx_suffix=".idx",
    cycles=(0, 6, 12, 18),
)

# GEFS individual members gec00 (control) + gep01..gep30 (perturbed).
# Not a ModelArchive by itself — use gefs_member_archive(member_id)
# below to build the archive for a specific member because the key
# template requires a per-member filename substitution.

def _all_gefs_member_names() -> list[str]:
    """Return [gec00, gep01, ..., gep30]."""
    return ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]


def gefs_member_archive(member_id: str) -> "ModelArchive":
    """
    Return a ModelArchive for a GEFS member.

    member_id: "gec00" (control) or "gep01".."gep30" (perturbed)
    """
    valid = set(_all_gefs_member_names())
    if member_id not in valid:
        raise ValueError(f"unknown GEFS member {member_id!r}")
    return ModelArchive(
        name=f"gefs_{member_id}",
        bucket="noaa-gefs-pds",
        key_template=("gefs.{yyyymmdd}/{cycle:02d}/atmos/pgrb2ap5/"
                      + member_id + ".t{cycle:02d}z.pgrb2a.0p50.f{fxx:03d}"),
        idx_suffix=".idx",
        cycles=(0, 6, 12, 18),
    )


# Pre-register every GEFS member in MODELS so acquire.py and other
# CLI tools can resolve a member name (e.g. "gefs_gep05") via the
# same lookup used for HRRR/GFS/NBM.
MODELS = {m.name: m for m in (HRRR, GFS, NBM, GEFS_MEAN)}
for _member in _all_gefs_member_names():
    _ma = gefs_member_archive(_member)
    MODELS[_ma.name] = _ma


# ───── idx parsing ──────────────────────────────────────────────────────

# idx line format:  msg_num : byte_offset : d=yyyymmddhh : variable : level : fcst_window :
# Example: "71:45853163:d=2026120512:TMP:2 m above ground:1 hour fcst:"
_IDX_LINE = re.compile(
    r"^(?P<msg>\d+):(?P<offset>\d+):d=(?P<init>\d{10}):"
    r"(?P<var>[^:]+):(?P<level>[^:]+):(?P<window>[^:]+):"
)


def fetch_idx(archive: ModelArchive, yyyymmdd: str, cycle: int, fxx: int) -> list[dict]:
    """Return the parsed idx as a list of dicts, one per message."""
    key = archive.key_template.format(yyyymmdd=yyyymmdd, cycle=cycle, fxx=fxx) + archive.idx_suffix
    cache = CACHE_DIR / archive.name / key
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        text = cache.read_text()
    else:
        r = _s3.get_object(Bucket=archive.bucket, Key=key)
        text = r["Body"].read().decode()
        cache.write_text(text)

    msgs = []
    for line in text.splitlines():
        m = _IDX_LINE.match(line.strip())
        if not m:
            continue
        msgs.append({
            "msg":    int(m.group("msg")),
            "offset": int(m.group("offset")),
            "init":   m.group("init"),
            "var":    m.group("var"),
            "level":  m.group("level"),
            "window": m.group("window"),
            "line":   line,
        })
    # Byte-end is the next message's offset, or EOF for the last. We can't
    # know EOF without a HEAD; set it to None here and look it up when the
    # specific message is actually fetched.
    return msgs


def find_message(messages: list[dict], var: str, level: str) -> Optional[dict]:
    """Return the first message matching var + level, else None."""
    for m in messages:
        if m["var"] == var and m["level"] == level:
            return m
    return None


# ───── byte-range fetch ─────────────────────────────────────────────────

def fetch_message_bytes(archive: ModelArchive, yyyymmdd: str, cycle: int, fxx: int,
                        start: int, end: Optional[int]) -> bytes:
    """Fetch [start, end] (inclusive) byte range for the GRIB object.
    If end is None, fetch start to EOF (last message in file)."""
    key = archive.key_template.format(yyyymmdd=yyyymmdd, cycle=cycle, fxx=fxx)
    cache = CACHE_DIR / archive.name / f"{key}__{start}_{end or 'eof'}.grib2"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return cache.read_bytes()

    rng = f"bytes={start}-{end if end is not None else ''}"
    r = _s3.get_object(Bucket=archive.bucket, Key=key, Range=rng)
    data = r["Body"].read()
    cache.write_bytes(data)
    return data


def extract_at_point(grib_bytes: bytes, lat: float, lon: float) -> tuple[float, dict]:
    """Parse a single-message GRIB2 slice and return (value_at_nearest_grid_point, meta)."""
    import xarray as xr
    tmp = CACHE_DIR / f"__inflight_{os.getpid()}_{time.time_ns()}.grib2"
    try:
        tmp.write_bytes(grib_bytes)
        ds = xr.open_dataset(tmp, engine="cfgrib",
                             backend_kwargs={"indexpath": ""})
        # ds has one data variable (we fetched one message)
        var_name = list(ds.data_vars)[0]
        da = ds[var_name]
        # Nearest neighbour to (lat, lon). HRRR is on a Lambert projection
        # so lat/lon come as 2D coords — use the full-array argmin.
        import numpy as np
        lats = np.asarray(da.latitude.values)
        lons = np.asarray(da.longitude.values)
        # Normalise 0-360 → ±180 if needed
        if lons.max() > 180:
            lons = np.where(lons > 180, lons - 360, lons)
        # Regular lat/lon grids (GFS, NBM CONUS) have 1-D coords; Lambert
        # projections (HRRR) have 2-D. Build a 2-D mesh in the 1-D case so
        # the distance array has the same shape as the data array.
        if lats.ndim == 1 and lons.ndim == 1:
            lons2, lats2 = np.meshgrid(lons, lats)
        else:
            lats2, lons2 = lats, lons
        dist = (lats2 - lat) ** 2 + (lons2 - lon) ** 2
        idx = np.unravel_index(np.argmin(dist), dist.shape)
        value = float(np.asarray(da.values)[idx])
        meta = {
            "var_name":        var_name,
            "grid_lat":        float(lats2[idx]),
            "grid_lon":        float(lons2[idx]),
            "grid_shape":      list(da.shape),
            "distance_deg2":   float(dist[idx]),
            "valid_time":      str(ds.valid_time.values) if "valid_time" in ds.coords else None,
        }
        return value, meta
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def extract_neighborhood(grib_bytes: bytes, lat: float, lon: float,
                           radius_km: int) -> tuple[list[dict], dict]:
    """Extract every grid point within radius_km of (lat, lon).

    Returns (points, meta) where points is a list of
      {grid_lat, grid_lon, distance_km, value}
    sorted ascending by distance. meta holds the var_name and the
    grid shape.

    Spatial/neighborhood directive #3: numerical model grid cells
    surrounding each verification location. For HRRR (3 km Lambert),
    radius_km = 15 → ~5×5 = 25 cells. For GFS/GEFS (0.5° ≈ 55 km),
    radius_km = 100 → ~3×3 = 9 cells.
    """
    import xarray as xr
    import numpy as np
    tmp = CACHE_DIR / f"__inflight_{os.getpid()}_{time.time_ns()}.grib2"
    try:
        tmp.write_bytes(grib_bytes)
        ds = xr.open_dataset(tmp, engine="cfgrib",
                              backend_kwargs={"indexpath": ""})
        var_name = list(ds.data_vars)[0]
        da = ds[var_name]
        lats = np.asarray(da.latitude.values)
        lons = np.asarray(da.longitude.values)
        if lons.max() > 180:
            lons = np.where(lons > 180, lons - 360, lons)
        if lats.ndim == 1 and lons.ndim == 1:
            lons2, lats2 = np.meshgrid(lons, lats)
        else:
            lats2, lons2 = lats, lons
        # Great-circle distance (small-angle haversine approximation)
        lat0_rad = np.radians(lat)
        dlat = np.radians(lats2 - lat)
        dlon = np.radians(lons2 - lon) * np.cos(lat0_rad)
        dist_km = 6371.0 * np.sqrt(dlat ** 2 + dlon ** 2)
        inside = dist_km <= radius_km
        idxs = np.argwhere(inside)
        values = np.asarray(da.values)
        points = []
        for (iy, ix) in idxs:
            points.append({
                "grid_lat":    float(lats2[iy, ix]),
                "grid_lon":    float(lons2[iy, ix]),
                "distance_km": float(dist_km[iy, ix]),
                "value":       float(values[iy, ix]),
            })
        points.sort(key=lambda p: p["distance_km"])
        meta = {
            "var_name":    var_name,
            "grid_shape":  list(da.shape),
            "radius_km":   radius_km,
            "n_points":    len(points),
            "center_lat":  lat,
            "center_lon":  lon,
        }
        return points, meta
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


# ───── high-level API ───────────────────────────────────────────────────

def fetch_point_value(
    model: str, run_date: str, cycle: int, fxx: int,
    var: str, level: str, lat: float, lon: float,
) -> dict:
    """
    Fetch a single value at a single point from a single archived forecast.

    model:    "hrrr" | "gfs" | "nbm"
    run_date: "YYYY-MM-DD" (UTC calendar date of the model run)
    cycle:    run hour UTC (00, 06, 12, 18 for GFS; hourly for HRRR/NBM)
    fxx:      forecast hour (e.g. 24 for a 24-hour lead)
    var:      exactly as it appears in the .idx — "TMP", "APCP", etc.
    level:    exactly as in the .idx — "2 m above ground", "surface", ...
    lat/lon:  point location in degrees
    """
    archive = MODELS[model]
    yyyymmdd = run_date.replace("-", "")

    retrieval_start = time.time()

    msgs = fetch_idx(archive, yyyymmdd, cycle, fxx)
    msg = find_message(msgs, var, level)
    if not msg:
        raise LookupError(
            f"No message matches var={var!r} level={level!r} in "
            f"{model} {run_date} {cycle:02d}Z f{fxx:03d}"
        )
    # byte range: start = this message's offset; end = next message's offset - 1
    start = msg["offset"]
    nxt = next((m for m in msgs if m["msg"] == msg["msg"] + 1), None)
    end  = (nxt["offset"] - 1) if nxt else None

    grib = fetch_message_bytes(archive, yyyymmdd, cycle, fxx, start, end)
    value, meta = extract_at_point(grib, lat, lon)

    return {
        "model":            model,
        "bucket":           archive.bucket,
        "key":              archive.key_template.format(yyyymmdd=yyyymmdd, cycle=cycle, fxx=fxx),
        "init_datetime":    f"{run_date}T{cycle:02d}:00:00+00:00",
        "fxx":              fxx,
        "valid_datetime":   (datetime.fromisoformat(f"{run_date}T{cycle:02d}:00:00+00:00")
                             + timedelta(hours=fxx)).isoformat(),
        "variable_idx":     msg["var"],
        "level_idx":        msg["level"],
        "forecast_window":  msg["window"],
        "byte_range":       [start, end],
        "idx_line":         msg["line"],
        "requested_lat":    lat,
        "requested_lon":    lon,
        "grid_lat":         meta["grid_lat"],
        "grid_lon":         meta["grid_lon"],
        "grid_shape":       meta["grid_shape"],
        "value":            value,
        "retrieved_at":     datetime.now(timezone.utc).isoformat(),
        "retrieval_seconds": round(time.time() - retrieval_start, 2),
    }


def fetch_neighborhood_values(
    model: str, run_date: str, cycle: int, fxx: int,
    var: str, level: str, lat: float, lon: float,
    radius_km: int,
) -> dict:
    """Spatial-neighborhood counterpart to fetch_point_value — returns
    every grid point within radius_km. Metadata mirrors the point fetch
    so downstream consumers can treat it as "fetch_point_value with a
    list of values instead of one scalar".

    Note: reuses the SAME byte-range as fetch_point_value — the GRIB
    message holds the full field; we're just extracting more points
    from it. No extra S3 traffic."""
    archive = MODELS[model]
    yyyymmdd = run_date.replace("-", "")
    retrieval_start = time.time()
    msgs = fetch_idx(archive, yyyymmdd, cycle, fxx)
    msg = find_message(msgs, var, level)
    if not msg:
        raise LookupError(
            f"No message matches var={var!r} level={level!r} in "
            f"{model} {run_date} {cycle:02d}Z f{fxx:03d}"
        )
    start = msg["offset"]
    nxt = next((m for m in msgs if m["msg"] == msg["msg"] + 1), None)
    end = (nxt["offset"] - 1) if nxt else None
    grib = fetch_message_bytes(archive, yyyymmdd, cycle, fxx, start, end)
    points, meta = extract_neighborhood(grib, lat, lon, radius_km)
    return {
        "model":            model,
        "bucket":           archive.bucket,
        "key":              archive.key_template.format(yyyymmdd=yyyymmdd, cycle=cycle, fxx=fxx),
        "init_datetime":    f"{run_date}T{cycle:02d}:00:00+00:00",
        "fxx":              fxx,
        "valid_datetime":   (datetime.fromisoformat(f"{run_date}T{cycle:02d}:00:00+00:00")
                              + timedelta(hours=fxx)).isoformat(),
        "variable_idx":     msg["var"],
        "level_idx":        msg["level"],
        "forecast_window":  msg["window"],
        "byte_range":       [start, end],
        "idx_line":         msg["line"],
        "requested_lat":    lat,
        "requested_lon":    lon,
        "radius_km":        radius_km,
        "points":           points,
        "n_points":         meta["n_points"],
        "retrieved_at":     datetime.now(timezone.utc).isoformat(),
        "retrieval_seconds": round(time.time() - retrieval_start, 2),
    }


if __name__ == "__main__":
    # Quick self-test: fetch HRRR 2-m temperature at our point.
    out = fetch_point_value(
        model="hrrr", run_date="2026-12-05", cycle=12, fxx=24,
        var="TMP", level="2 m above ground",
        lat=39.9499, lon=-84.9385,
    )
    print(json.dumps(out, indent=2))

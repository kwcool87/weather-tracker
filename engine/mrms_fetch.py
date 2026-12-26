"""
engine/mrms_fetch.py — live MRMS reflectivity acquisition for
engine.live_nowcast.

Fetches MergedReflectivityComposite GRIB2 files from NOAA's public
S3 bucket (`noaa-mrms-pds`), decodes to a numpy array clipped to a
box around FTCY, and returns a list of frames with their
(reflectivity_dbz, valid_utc, grid index for FTCY) for pysteps.

Public bucket; no AWS credentials required. Each file is published
every ~2 minutes. We subsample to a configurable cadence to keep
bandwidth and compute reasonable.
"""

from __future__ import annotations

import gzip
import io
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BUCKET = "noaa-mrms-pds"
# Composite reflectivity (column-maximum). Candidate product names,
# tried in order on the first fetch — we settle on the first one whose
# folder for today has keys. The _00.50 suffix is the altitude level
# (500 m); _00.00 doesn't exist for this product family.
PRODUCT_CANDIDATES = [
    "MergedReflectivityQComposite_00.50",
    "MergedReflectivityComposite_00.50",
    "MergedReflectivityQCComposite_00.50",
    "MergedBaseReflectivity_00.50",
]
# Resolved at module import after a probe. Set to the first product
# with live keys, cached for the life of the process.
PRODUCT: str | None = None


def recent_composite_reflectivity(
    now_utc: datetime,
    num_frames: int = 6,
    cadence_min: int = 10,
    lat: float = 39.95,
    lon: float = -84.94,
    box_km: int = 200,
) -> list[dict]:
    """Return up to `num_frames` recent MergedReflectivityComposite frames,
    each clipped to a box_km box around (lat, lon).

    Each frame dict:
      - reflectivity_dbz: numpy 2D array
      - valid_utc: str
      - ftcy_grid_index: (i, j) tuple into reflectivity_dbz for (lat, lon)
      - source_key: S3 key
    """
    import boto3
    import xarray as xr
    import numpy as np
    from botocore import UNSIGNED
    from botocore.config import Config

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

    # Resolve product name on first call (or if cached is stale)
    global PRODUCT
    if PRODUCT is None:
        PRODUCT = _resolve_product(s3, now_utc)
        if PRODUCT is None:
            raise RuntimeError(
                "No MRMS composite reflectivity product resolved. "
                f"Tried: {PRODUCT_CANDIDATES}. "
                "None had keys in today's or yesterday's folder."
            )

    # Find the most recent available times (nowcast runs tail observations
    # by ~2-3 min to allow publishing)
    want_times = []
    anchor = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=3)
    # Snap anchor to nearest `cadence_min` boundary
    anchor_min = anchor.minute - (anchor.minute % cadence_min)
    anchor = anchor.replace(minute=anchor_min)
    for i in range(num_frames):
        t = anchor - timedelta(minutes=i * cadence_min)
        want_times.append(t)
    want_times.sort()

    import sys as _sys
    frames = []
    skip_stats = {"no_key": 0, "download": 0, "decode": 0, "clip": 0, "ok": 0}
    for want in want_times:
        key = _best_key_near(s3, want)
        if not key:
            skip_stats["no_key"] += 1
            continue
        try:
            buf = _download(s3, key)
        except Exception as e:
            skip_stats["download"] += 1
            print(f"[mrms_fetch] download {key} failed: {e}", file=_sys.stderr)
            continue
        try:
            ds = _decode_grib2(buf)
        except Exception as e:
            skip_stats["decode"] += 1
            print(f"[mrms_fetch] decode {key} failed: {type(e).__name__}: {e!r}", file=_sys.stderr)
            # Dump buffer head to help diagnose (should be GRIB2 magic bytes 'GRIB')
            print(f"[mrms_fetch]   buf[:8] = {buf[:8]!r} (len={len(buf)})", file=_sys.stderr)
            continue
        da = _clip_box(ds, lat, lon, box_km)
        if da is None or da.size == 0:
            skip_stats["clip"] += 1
            print(f"[mrms_fetch] clip {key} returned empty (lat={lat},lon={lon},box_km={box_km})",
                  file=_sys.stderr)
            continue
        idx = _grid_index(da, lat, lon)
        frames.append({
            "reflectivity_dbz": da.values.astype("float32"),
            "lats":             da["latitude"].values,
            "lons":             da["longitude"].values,
            "valid_utc":        want.isoformat(),
            "ftcy_grid_index":  idx,
            "source_key":       key,
        })
        skip_stats["ok"] += 1
    print(f"[mrms_fetch] frame summary: {skip_stats}", file=_sys.stderr)
    return frames


def _resolve_product(s3, now_utc: datetime) -> str | None:
    """Probe `PRODUCT_CANDIDATES` against today's and yesterday's folders
    in the MRMS bucket; return the first one with any keys. Prints
    verbose diagnostics so Actions logs show which products exist."""
    import sys as _sys
    for cand in PRODUCT_CANDIDATES:
        for day_offset in (0, -1):
            day = now_utc + timedelta(days=day_offset)
            yyyymmdd = day.strftime("%Y%m%d")
            prefix = f"CONUS/{cand}/{yyyymmdd}/"
            try:
                r = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=5)
            except Exception as e:
                print(f"[mrms_fetch] probe {prefix} errored: {e}", file=_sys.stderr)
                continue
            n = r.get("KeyCount", 0)
            if n > 0:
                print(f"[mrms_fetch] resolved PRODUCT={cand} ({n} keys in {prefix})",
                      file=_sys.stderr)
                return cand
            print(f"[mrms_fetch] probe {prefix}: empty", file=_sys.stderr)
    return None


def _best_key_near(s3, want_dt: datetime, tolerance_s: int = 600) -> str | None:
    """Find the S3 key closest to `want_dt` within +/- `tolerance_s` seconds.
    Tries today's folder AND yesterday's (for UTC midnight boundary cases).
    Logs verbosely when no key is found so Actions logs make debugging easy."""
    import sys as _sys
    want_ts = want_dt.timestamp()
    best_key, best_diff = None, None
    checked_prefixes = []
    total_keys_seen = 0

    for day_offset in (0, -1, 1):
        day = want_dt + timedelta(days=day_offset)
        yyyymmdd = day.strftime("%Y%m%d")
        prefix = f"CONUS/{PRODUCT}/{yyyymmdd}/"
        checked_prefixes.append(prefix)
        paginator = s3.get_paginator("list_objects_v2")
        page_seen = 0
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix, MaxKeys=1000):
            for obj in page.get("Contents", []):
                page_seen += 1
                k = obj["Key"]
                try:
                    stem = k.rsplit("/", 1)[1]
                    hhmmss = stem.rsplit("-", 1)[1].split(".")[0]
                    dt = datetime.strptime(yyyymmdd + hhmmss, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
                except (IndexError, ValueError):
                    continue
                diff = abs(dt.timestamp() - want_ts)
                if diff > tolerance_s:
                    continue
                if best_diff is None or diff < best_diff:
                    best_key, best_diff = k, diff
        total_keys_seen += page_seen
        if best_key is not None:
            break    # don't scan more days once we have a hit
    if best_key is None:
        print(f"[mrms_fetch] no key near {want_dt.isoformat()} within {tolerance_s}s. "
              f"Prefixes checked: {checked_prefixes} (total keys listed: {total_keys_seen})",
              file=_sys.stderr)
    return best_key


def _download(s3, key: str) -> bytes:
    r = s3.get_object(Bucket=BUCKET, Key=key)
    data = r["Body"].read()
    if key.endswith(".gz"):
        data = gzip.decompress(data)
    return data


def _decode_grib2(buf: bytes):
    """Decode a MRMS GRIB2 message to an xarray DataArray with latitude
    and longitude coordinates via GDAL (rasterio).

    We used cfgrib initially; it raises AssertionError on MRMS's
    local-use templates. GDAL's built-in GRIB2 driver reads MRMS files
    correctly.
    """
    import os as _os
    import sys as _sys
    import numpy as np
    import xarray as xr
    import rasterio
    fd, path = tempfile.mkstemp(suffix=".grib2", prefix="mrms_")
    try:
        with _os.fdopen(fd, "wb") as fh:
            fh.write(buf)
            fh.flush()
            _os.fsync(fh.fileno())
        if not _os.path.exists(path):
            raise RuntimeError(f"tempfile {path} missing after write")
        try:
            with rasterio.open(path) as src:
                arr = src.read(1).astype("float32")
                # Build lat/lon coordinate arrays from the affine transform.
                transform = src.transform
                width, height = src.width, src.height
                # Pixel centers
                cols = np.arange(width)
                rows = np.arange(height)
                xs = transform[0] * (cols + 0.5) + transform[2]
                ys = transform[4] * (rows + 0.5) + transform[5]
                # MRMS GRIB2 is typically on a lat/lon grid; xs are
                # longitudes (0..360 convention) and ys are latitudes.
                # Some GDAL versions report longitudes already in -180..180;
                # normalize for consistent clipping downstream.
                xs = np.where(xs > 180, xs - 360, xs)
                nodata = src.nodata
                if nodata is not None:
                    arr = np.where(arr == nodata, np.nan, arr)
            da = xr.DataArray(
                arr,
                dims=("latitude", "longitude"),
                coords={"latitude": ys, "longitude": xs},
                name="reflectivity_dbz",
            )
            return da
        except Exception as e:
            print(f"[mrms_fetch] gdal decode failed on {path}: {type(e).__name__}: {e}",
                  file=_sys.stderr)
            raise
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


def _clip_box(da, lat: float, lon: float, box_km: int):
    """Clip a 2D DataArray to a box_km box around (lat, lon). Assumes
    longitudes in the -180..180 convention (GDAL path normalizes this)."""
    dlat = box_km / 111.0
    dlon = box_km / (111.0 * 0.78)
    try:
        lats = da["latitude"].values
        # Latitudes may be descending; use the right slice order
        if lats[0] > lats[-1]:
            lat_slice = slice(lat + dlat, lat - dlat)
        else:
            lat_slice = slice(lat - dlat, lat + dlat)
        return da.sel(latitude=lat_slice,
                       longitude=slice(lon - dlon, lon + dlon))
    except Exception:
        return None


def _grid_index(da, lat: float, lon: float):
    """Return (i, j) index of the cell nearest (lat, lon) in da.
    Longitudes assumed in -180..180 convention."""
    import numpy as np
    lons = da["longitude"].values
    lats = da["latitude"].values
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    return (i, j)

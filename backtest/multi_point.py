"""
multi_point.py — extract N station values from a single GRIB2 byte-range.

Scaling backtests from one point to 5-10+ stations is impractical if each
station requires its own S3 fetch — the cache cost multiplies, and the
GRIB parse cost dominates anyway. The right design: download the message
once, parse it once, then sample the grid at every station of interest.

This module wraps `backtest.archive_fetch.fetch_point_value` into a batch
form: `fetch_point_values(stations, ...)` returns one result dict per
station from a single download + single parse.

Nearest-neighbour is computed per station against the already-materialised
grid, so N stations costs ~O(N × grid_size) in memory arithmetic — trivial
compared to the GRIB fetch and parse.
"""

from __future__ import annotations

import io
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

from backtest.archive_fetch import (
    MODELS, CACHE_DIR, fetch_idx, find_message, fetch_message_bytes,
)


def _extract_multi(grib_bytes: bytes, stations: list[dict]) -> list[dict]:
    """Parse one message slice and sample it at each station."""
    import numpy as np
    import xarray as xr

    tmp = CACHE_DIR / f"__inflight_{os.getpid()}_{time.time_ns()}.grib2"
    tmp.write_bytes(grib_bytes)
    try:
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

        vals = np.asarray(da.values)
        valid_time = (str(ds.valid_time.values)
                      if "valid_time" in ds.coords else None)

        out = []
        for st in stations:
            dist = (lats2 - st["lat"]) ** 2 + (lons2 - st["lon"]) ** 2
            idx = np.unravel_index(np.argmin(dist), dist.shape)
            out.append({
                "station_id":      st["id"],
                "requested_lat":   st["lat"],
                "requested_lon":   st["lon"],
                "grid_lat":        float(lats2[idx]),
                "grid_lon":        float(lons2[idx]),
                "grid_shape":      list(da.shape),
                "distance_deg2":   float(dist[idx]),
                "value":           float(vals[idx]),
                "valid_time":      valid_time,
            })
        return out
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def fetch_point_values(
    stations: list[dict],
    model: str, run_date: str, cycle: int, fxx: int,
    var: str, level: str,
) -> list[dict]:
    """
    Fetch var/level at every station from a single GRIB2 byte-range.

    Returns a list of dicts, one per station, carrying the same provenance
    fields the single-point API returns (bucket, key, byte range, idx
    line, etc.) plus the per-station grid coords and value.
    """
    archive = MODELS[model]
    yyyymmdd = run_date.replace("-", "")

    t0 = time.time()
    msgs = fetch_idx(archive, yyyymmdd, cycle, fxx)
    msg = find_message(msgs, var, level)
    if not msg:
        raise LookupError(
            f"No message matches var={var!r} level={level!r} in "
            f"{model} {run_date} {cycle:02d}Z f{fxx:03d}"
        )
    start = msg["offset"]
    nxt = next((m for m in msgs if m["msg"] == msg["msg"] + 1), None)
    end  = (nxt["offset"] - 1) if nxt else None

    grib = fetch_message_bytes(archive, yyyymmdd, cycle, fxx, start, end)
    per_station = _extract_multi(grib, stations)

    valid_dt = (datetime.fromisoformat(f"{run_date}T{cycle:02d}:00:00+00:00")
                + timedelta(hours=fxx)).isoformat()
    retrieval_seconds = round(time.time() - t0, 2)

    # Enrich each per-station row with the shared provenance
    for row in per_station:
        row.update({
            "model":            model,
            "bucket":           archive.bucket,
            "key":              archive.key_template.format(yyyymmdd=yyyymmdd,
                                                             cycle=cycle, fxx=fxx),
            "init_datetime":    f"{run_date}T{cycle:02d}:00:00+00:00",
            "fxx":              fxx,
            "valid_datetime":   valid_dt,
            "variable_idx":     msg["var"],
            "level_idx":        msg["level"],
            "forecast_window":  msg["window"],
            "byte_range":       [start, end],
            "idx_line":         msg["line"],
            "retrieved_at":     datetime.now(timezone.utc).isoformat(),
            "retrieval_seconds": retrieval_seconds,
        })
    return per_station


if __name__ == "__main__":
    # Pilot: fetch HRRR 2m-temp fxx=24 for all backtest stations in one go
    import json
    from backtest.stations import backtest_stations, STATIONS
    stations = backtest_stations()
    rows = fetch_point_values(
        stations=stations,
        model="hrrr", run_date="2026-12-05", cycle=12, fxx=24,
        var="TMP", level="2 m above ground",
    )
    print(f"\nFetched {len(rows)} stations in {rows[0]['retrieval_seconds']}s "
          f"(single GRIB download + parse)\n")
    print(f"{'Station':<6} {'Name':<48} {'Grid-lat':>9} {'Grid-lon':>10} {'T (K)':>7} {'T (°F)':>7}")
    print("-" * 95)
    for r in rows:
        name = next((s['name'] for s in STATIONS if s['id'] == r['station_id']), '')
        t_f = r["value"] * 9.0 / 5.0 - 459.67
        print(f"{r['station_id']:<6} {name:<48} "
              f"{r['grid_lat']:>9.4f} {r['grid_lon']:>10.4f} "
              f"{r['value']:>7.2f} {t_f:>7.2f}")

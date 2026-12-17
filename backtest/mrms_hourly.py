"""
mrms_hourly.py — fetch MRMS gauge-adjusted hourly QPE from NOAA Open
Data on AWS.

MRMS (Multi-Radar Multi-Sensor) provides gauge-adjusted
precipitation estimates on a ~1 km CONUS grid. The hourly QPE is at
noaa-mrms-pds, specifically:

  s3://noaa-mrms-pds/CONUS/MultiSensor_QPE_01H_Pass2/
      YYYYMMDD/MRMS_MultiSensor_QPE_01H_Pass2_00.00_YYYYMMDD-HHMMSS.grib2.gz

Two-pass variants exist: Pass1 is the first hourly estimate; Pass2
incorporates late-arriving gauge data (released ~2 hours after the
observation). Pass2 is preferred for retrospective verification.

This module fetches, decodes, and extracts station-point values for
MRMS hourly QPE. Produces records of the form:

  {
    "station_id": "IND",
    "hour_utc":   "2026-11-01T12:00:00+00:00",  # end of accumulation
    "precip_in":  0.015,
    "source":     "mrms_pass2",
    "retrieved_at": "2026-12-16T02:30:00+00:00",
  }

This is the directive-mandated INDEPENDENT hourly observation source
— actual radar-derived measurements, not ERA5 reanalysis.

Scheduling notes:
  - Pass2 released ~2 hours after the hour it measures
  - A full day = 24 fetches (one per hour)
  - Each GRIB is ~1-3 MB compressed; extraction is fast for point values

This module uses the same NOAA Open Data S3 path through archive_fetch
infrastructure.
"""

from __future__ import annotations

import gzip
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

from backtest.stations import backtest_stations

ROOT = Path(__file__).resolve().parent.parent
MRMS_DIR = ROOT / "backtest" / "data" / "observations" / "mrms_hourly"
BUCKET   = "noaa-mrms-pds"

# Pass2 key template — the filename has HHMMSS suffix and 00.00 prefix
# giving total mm over the past hour, grid-cell max over the forecast
# window. The suffix is HHMMSS of the END-of-hour timestamp.
#
# Observed path convention from NOAA documentation:
#   CONUS/MultiSensor_QPE_01H_Pass2/YYYYMMDD/
#     MRMS_MultiSensor_QPE_01H_Pass2_00.00_YYYYMMDD-HHMMSS.grib2.gz
# NOTE: the actual bucket path includes the "_00.00" (surface level
# suffix) as part of the directory name, NOT just the filename.
# Verified via mrms_probe listing against s3://noaa-mrms-pds.
KEY_TEMPLATE = (
    "CONUS/MultiSensor_QPE_01H_Pass2_00.00/{yyyymmdd}/"
    "MRMS_MultiSensor_QPE_01H_Pass2_00.00_{yyyymmdd}-{hhmmss}.grib2.gz"
)

_s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))


def mrms_s3_key(end_utc: datetime) -> str:
    """Key for the MRMS Pass2 hour ENDING at end_utc. MRMS publishes at
    the top of the hour; the HHMMSS component is HH0000."""
    return KEY_TEMPLATE.format(
        yyyymmdd=end_utc.strftime("%Y%m%d"),
        hhmmss=end_utc.strftime("%H%M%S"),
    )


def _fetch_mrms_grib_bytes(end_utc: datetime) -> bytes:
    """Download and gunzip one MRMS hourly GRIB. Returns raw GRIB2 bytes."""
    key = mrms_s3_key(end_utc)
    r = _s3.get_object(Bucket=BUCKET, Key=key)
    gz = r["Body"].read()
    with gzip.GzipFile(fileobj=io.BytesIO(gz)) as f:
        return f.read()


def _extract_station_values(grib_bytes: bytes, stations: list[dict]) -> dict[str, float]:
    """
    Load the one-message MRMS GRIB and extract the value at each
    station's lat/lon via nearest-grid-point lookup. Returns
    {station_id: precip_mm_in_past_hour}.

    MRMS GRIB stores values in mm/hr (for 01H QPE: mm accumulated in
    the past hour at each cell). Missing value sentinel is -3.
    """
    import tempfile
    import xarray as xr
    import numpy as np

    out: dict[str, float] = {}
    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as fp:
        fp.write(grib_bytes)
        tmp_path = fp.name
    try:
        ds = xr.open_dataset(tmp_path, engine="cfgrib",
                              backend_kwargs={"indexpath": ""})
        var = next(iter(ds.data_vars))
        da  = ds[var]
        # MRMS grid: regular 1D lat/lon
        lats = np.asarray(da.latitude.values)
        lons = np.asarray(da.longitude.values)
        # Normalise longitude: MRMS may use 0..360 or -180..180
        lon_min, lon_max = lons.min(), lons.max()
        for s in stations:
            s_lat = s.get("lat")
            s_lon = s.get("lon")
            if s_lat is None or s_lon is None:
                continue
            # Convert station lon to the grid's convention
            target_lon = s_lon if (lon_min < 0) else (s_lon % 360)
            iy = int(np.argmin(np.abs(lats - s_lat)))
            ix = int(np.argmin(np.abs(lons - target_lon)))
            val = float(da.values[iy, ix])
            # Handle MRMS missing / unknown sentinel (-3)
            if val < 0:
                val = 0.0
            out[s["id"]] = val
    finally:
        try:
            Path(tmp_path).unlink()
        except OSError:
            pass
    return out


def fetch_mrms_hour(end_utc: datetime, stations: list[dict] | None = None,
                    ) -> dict[str, dict]:
    """
    Fetch one hour of MRMS Pass2 QPE for all stations.

    Returns {station_id: {precip_mm, precip_in, retrieved_at}}.
    If the key doesn't exist, returns {"_missing_key": <key>}.
    On other errors, {"_error": ...}.
    """
    stations = stations or [s for s in backtest_stations() if s.get("lat") is not None]
    key = mrms_s3_key(end_utc)
    try:
        grib_bytes = _fetch_mrms_grib_bytes(end_utc)
    except _s3.exceptions.NoSuchKey:
        return {"_missing_key": key}
    except Exception as e:
        # Botocore catches 404s as ClientError, not NoSuchKey on non-list ops
        err_s = str(e)
        if "NoSuchKey" in err_s or "404" in err_s:
            return {"_missing_key": key}
        return {"_error": err_s, "_key": key}
    vals_mm = _extract_station_values(grib_bytes, stations)
    now = datetime.now(timezone.utc).isoformat()
    out = {}
    for sid, mm in vals_mm.items():
        out[sid] = {
            "precip_mm":    round(mm, 3),
            "precip_in":    round(mm * 0.0393700787, 4),
            "retrieved_at": now,
        }
    return out


def acquire_hourly_mrms(start: datetime, end: datetime,
                         stations: list[dict] | None = None) -> dict:
    """
    Fetch MRMS Pass2 for every hour in [start, end], inclusive.
    Writes per-station JSONL under MRMS_DIR.

    Returns summary with counts.
    """
    stations = stations or [s for s in backtest_stations() if s.get("lat") is not None]
    MRMS_DIR.mkdir(parents=True, exist_ok=True)

    # Existing-hour deduplication per station
    existing = {s["id"]: set() for s in stations}
    for s in stations:
        path = MRMS_DIR / f"{s['id']}.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    existing[r["station_id"]].add(r["hour_utc"])
                except (json.JSONDecodeError, KeyError):
                    continue

    counts = {s["id"]: 0 for s in stations}
    errors = []
    cur = start.replace(minute=0, second=0, microsecond=0)
    end_marker = end.replace(minute=0, second=0, microsecond=0)
    while cur <= end_marker:
        hour_iso = cur.isoformat()
        need_this_hour = [
            s for s in stations if hour_iso not in existing[s["id"]]
        ]
        if need_this_hour:
            hour_vals = fetch_mrms_hour(cur, need_this_hour)
            if "_error" in hour_vals:
                errors.append({"hour": hour_iso, "error": hour_vals["_error"]})
            elif "_missing_key" in hour_vals:
                # S3 object doesn't exist for this hour — common for
                # the most recent hour (Pass2 lag) or data retention.
                errors.append({"hour": hour_iso,
                                 "missing_key": hour_vals["_missing_key"]})
            else:
                for sid, vals in hour_vals.items():
                    rec = {
                        "station_id":   sid,
                        "hour_utc":     hour_iso,
                        "precip_mm":    vals["precip_mm"],
                        "precip_in":    vals["precip_in"],
                        "source":       "mrms_pass2",
                        "retrieved_at": vals["retrieved_at"],
                    }
                    path = MRMS_DIR / f"{sid}.jsonl"
                    with open(path, "a") as fp:
                        fp.write(json.dumps(rec) + "\n")
                    counts[sid] += 1
        cur += timedelta(hours=1)

    return {"counts": counts, "errors": errors[:20]}


def probe_bucket(date_str: str = None, prefix: str = "CONUS/", max_keys: int = 50):
    """Debugging helper — list objects under a prefix to discover the
    real path structure. date_str formats the prefix to narrow results."""
    if date_str:
        prefix = f"{prefix}MultiSensor_QPE_01H_Pass2/{date_str}/"
    response = _s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, MaxKeys=max_keys)
    return [obj["Key"] for obj in response.get("Contents", [])]


if __name__ == "__main__":
    import sys
    from datetime import datetime, timedelta, timezone
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        date_str = sys.argv[2] if len(sys.argv) > 2 else None
        keys = probe_bucket(date_str)
        print(f"Found {len(keys)} keys under prefix:")
        for k in keys[:20]:
            print(f"  {k}")
    else:
        # Pilot: one recent full day
        now = datetime.now(timezone.utc)
        target_day = now - timedelta(days=3)
        start = target_day.replace(hour=0, minute=0, second=0, microsecond=0)
        end   = start + timedelta(hours=23)
        print(f"Pilot: fetching MRMS Pass2 for {start.date()}  "
              f"({start.isoformat()} → {end.isoformat()})")
        summary = acquire_hourly_mrms(start, end)
        print(json.dumps(summary, indent=2))

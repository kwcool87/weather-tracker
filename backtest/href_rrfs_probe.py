"""
href_rrfs_probe.py — probe NOAA Open Data for HREF and RRFS
high-resolution ensemble availability.

Directive priority #3 (latest turn): "Probe historical HREF, RRFS
and other applicable high-resolution ensemble archives. Begin actual
acquisition wherever feasible."

HREF  (High-Resolution Ensemble Forecast): 10 members, 3-km, 1-48h.
      Historically served from `noaa-hrrr-bdp-pds`'s HREF subset,
      or from HREFv3 S3 bucket. Daily forecasts since ~2017.
RRFS  (Rapid Refresh Forecast System): HRRR replacement, launched
      operationally in 2024. Server: `noaa-rrfs-pds` or similar.

Approach: list S3 keys under candidate prefixes for each bucket,
report structure findings.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "href_rrfs_probe.json"

CANDIDATE_BUCKETS = (
    "noaa-href-pds",
    "noaa-nbm-grib2-pds",
    "noaa-rrfs-pds",
    "noaa-hrrr-bdp-pds",
    "noaa-gefs-pds",
)

CANDIDATE_PREFIXES = [
    # HREF guesses
    "href.20261201/",
    "hiresw.20261201/",
    "href.20261217/",
    # RRFS guesses
    "rrfs.20261201/",
    "rrfs_a.20261201/",
    "rrfs-a.20261201/",
    # Generic
    "",
]


def _list_bucket_top(bucket: str) -> list[str]:
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    try:
        r = s3.list_objects_v2(Bucket=bucket, MaxKeys=15, Delimiter="/")
    except Exception as e:
        return [f"ERROR: {e}"]
    prefixes = [p["Prefix"] for p in r.get("CommonPrefixes", [])]
    keys = [o["Key"] for o in r.get("Contents", [])]
    return prefixes + keys


def _list_under_prefix(bucket: str, prefix: str, max_keys: int = 5) -> list[str]:
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    try:
        r = s3.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=max_keys,
                                Delimiter="/")
    except Exception as e:
        return [f"ERROR: {e}"]
    prefixes = [p["Prefix"] for p in r.get("CommonPrefixes", [])]
    keys = [o["Key"] for o in r.get("Contents", [])]
    return prefixes + keys


def run():
    report: dict = {"generated_at": datetime.utcnow().isoformat() + "Z",
                     "buckets": {}}
    for b in CANDIDATE_BUCKETS:
        print(f"\n=== bucket: {b} ===")
        top = _list_bucket_top(b)
        print(f"  top-level (first 15): {top[:15]}")
        report["buckets"][b] = {"top_level_sample": top[:30]}
        # Probe a few hopeful prefixes
        for pref in CANDIDATE_PREFIXES:
            keys = _list_under_prefix(b, pref)
            if keys and not any(k.startswith("ERROR") for k in keys):
                print(f"  prefix={pref!r}: {keys[:3]}")
                report["buckets"][b][f"prefix:{pref}"] = keys[:5]
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n[probe] wrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    run()

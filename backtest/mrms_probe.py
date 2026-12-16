"""
mrms_probe.py — list ACTUAL S3 keys in noaa-mrms-pds to discover
the real path structure for reflectivity and QPE products.

Run from a workflow to produce backtest/mrms_s3_listing.jsonl.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "backtest" / "mrms_s3_listing.jsonl"


def list_bucket_prefix(prefix: str, max_keys: int = 100) -> list[str]:
    """List S3 keys under a prefix (unsigned, no credentials required)."""
    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    try:
        r = s3.list_objects_v2(Bucket="noaa-mrms-pds", Prefix=prefix,
                                 MaxKeys=max_keys)
        return [obj["Key"] for obj in r.get("Contents", [])]
    except Exception as e:
        return [f"__ERROR__ {e!s:.200s}"]


def run():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1))
    today_str = yesterday.strftime("%Y%m%d")

    probes = [
        # Top-level listing
        "CONUS/",
        # Common reflectivity product prefix variations
        "CONUS/MergedReflectivityQCComposite/",
        "CONUS/MergedReflectivityQCComposite_00.50/",
        "CONUS/MergedBaseReflectivityQC_00.50/",
        "CONUS/ReflectivityAtLowestAltitude_00.50/",
        f"CONUS/MergedReflectivityQCComposite/{today_str}/",
        f"CONUS/MergedReflectivityQCComposite_00.50/{today_str}/",
        # QPE variations
        "CONUS/MultiSensor_QPE_01H_Pass2/",
        f"CONUS/MultiSensor_QPE_01H_Pass2/{today_str}/",
        "CONUS/GaugeOnly_QPE_01H/",
    ]

    results = []
    for prefix in probes:
        keys = list_bucket_prefix(prefix, max_keys=20)
        results.append({"prefix": prefix, "sample_keys": keys[:10]})

    with open(OUTPUT, "w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")

    print(f"Wrote {len(results)} probe results to {OUTPUT}")
    for r in results:
        print(f"\n--- {r['prefix']} ---")
        for k in r["sample_keys"][:5]:
            print(f"  {k}")


if __name__ == "__main__":
    run()

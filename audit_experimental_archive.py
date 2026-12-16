"""
audit_experimental_archive.py — classify records in the immutable
experimental_precip_archive as PROSPECTIVE or HISTORICAL_REPLAY.

Directive mandate: "Never include historical replay records in
prospective accuracy comparisons. Preserve the original records for
auditing rather than silently deleting or modifying them."

Classification rule:
  PROSPECTIVE:   target_date_end_utc > issuance_utc
                 (at least part of the target period still future at issuance)
  HISTORICAL_REPLAY: target_date fully ended before issuance_utc

For daily records, target_date_end_utc = target_date next-local-midnight ET.
Converted to UTC: for ET day D, end = D+1 00:00 ET = D 05:00 UTC
(standard time) or D 04:00 UTC (daylight). We use 05:00 UTC as the
conservative upper bound.

Writes:
  data/experimental_archive_audit.jsonl — one classification per record
  data/experimental_archive_audit_summary.json — counts

Does NOT modify the original archive.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ARCHIVE_PATH = ROOT / "data" / "experimental_precip_archive.jsonl"
AUDIT_LOG    = ROOT / "data" / "experimental_archive_audit.jsonl"
SUMMARY_PATH = ROOT / "data" / "experimental_archive_audit_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _target_end_utc(target_date_iso: str) -> datetime:
    """Return the UTC datetime at which this ET target day ENDS
    (next-day local midnight → UTC)."""
    y, m, d = (int(p) for p in target_date_iso.split("-"))
    start_et = datetime(y, m, d, 0, 0, 0, tzinfo=ET)
    end_et = start_et + timedelta(days=1)
    return end_et.astimezone(timezone.utc)


def classify(record: dict) -> dict:
    """Return classification dict for one archive record."""
    target_date = record.get("target_date")
    issuance_iso = record.get("issuance_utc")
    if not target_date or not issuance_iso:
        return {"classification": "MALFORMED",
                "reason": "missing target_date or issuance_utc"}
    issuance = datetime.fromisoformat(issuance_iso)
    if issuance.tzinfo is None:
        issuance = issuance.replace(tzinfo=timezone.utc)
    target_end_utc = _target_end_utc(target_date)
    hours_past_target = (issuance - target_end_utc).total_seconds() / 3600
    if hours_past_target >= 0:
        return {
            "classification":      "HISTORICAL_REPLAY",
            "hours_past_target":   round(hours_past_target, 2),
            "reason":              f"issued {round(hours_past_target,1)}h AFTER target "
                                    f"day ended",
        }
    # Compute the target_start to check how early we issued
    target_start_utc = target_end_utc - timedelta(days=1)
    hours_before_target = (target_start_utc - issuance).total_seconds() / 3600
    if hours_before_target >= 0:
        return {
            "classification":      "PROSPECTIVE",
            "hours_before_target": round(hours_before_target, 2),
            "reason":              f"issued {round(hours_before_target,1)}h BEFORE "
                                    f"target day started",
        }
    # Issued during target day
    return {
        "classification":   "IN_PROGRESS",
        "fraction_elapsed": round(1 - (target_end_utc - issuance).total_seconds()
                                    / (24 * 3600), 3),
        "reason":           "issued DURING target day",
    }


def run():
    if not ARCHIVE_PATH.exists():
        print("[audit] no archive file found.")
        return

    counts = {
        "PROSPECTIVE":        0,
        "IN_PROGRESS":        0,
        "HISTORICAL_REPLAY":  0,
        "MALFORMED":          0,
    }
    with open(AUDIT_LOG, "w") as fp:
        for line in ARCHIVE_PATH.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            cls = classify(r)
            fp.write(json.dumps({**r, **cls}) + "\n")
            counts[cls["classification"]] = counts.get(cls["classification"], 0) + 1

    total = sum(counts.values())
    SUMMARY_PATH.write_text(json.dumps({
        "total_records": total,
        "counts":        counts,
        "classification_rule": {
            "PROSPECTIVE":       "issuance_utc < target_date_start_utc",
            "IN_PROGRESS":       "target_date_start_utc <= issuance_utc < target_date_end_utc",
            "HISTORICAL_REPLAY": "issuance_utc >= target_date_end_utc",
            "MALFORMED":         "missing target_date or issuance_utc",
        },
    }, indent=2))

    print(f"\n=== Experimental archive audit ===\n")
    print(f"Total records:     {total}")
    print(f"PROSPECTIVE:       {counts['PROSPECTIVE']} "
          f"({counts['PROSPECTIVE']/total*100:.1f}%)")
    print(f"IN_PROGRESS:       {counts['IN_PROGRESS']} "
          f"({counts['IN_PROGRESS']/total*100:.1f}%)")
    print(f"HISTORICAL_REPLAY: {counts['HISTORICAL_REPLAY']} "
          f"({counts['HISTORICAL_REPLAY']/total*100:.1f}%)")
    print(f"MALFORMED:         {counts['MALFORMED']}")
    print(f"\nAudit written to {AUDIT_LOG}")
    print(f"ONLY PROSPECTIVE records should be used in prospective accuracy.")


if __name__ == "__main__":
    run()

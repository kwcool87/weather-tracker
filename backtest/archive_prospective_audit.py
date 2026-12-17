"""Audit of data/prospective_forecasts.jsonl for prospective integrity.

Directive #2: "Audit all existing experimental forecast archive records.
Classify records issued after their target periods began or ended
appropriately. Never include historical replay records in prospective
accuracy comparisons. Preserve the original records for auditing
rather than silently deleting or modifying them. Add automated
verification that operational forecast valid periods are genuinely
prospective."

Directive #3: "Four daily issuances must incorporate updated numerical
guidance when available. Do not repeatedly issue forecasts from the
same canonical 06Z initialization and treat them as independent updated
forecasts. Record source cycle changes, input ages, forecast revisions
and issuance timestamps."

Writes:
  data/experimental_archive_classified.jsonl
    One row per prospective-archive record with added fields:
      prospective_status: strictly_prospective / in_period / historical_replay
      input_age_hours:    issuance_utc - earliest(model_inits)
      update_novelty:     "fresh_cycle" / "same_cycle_as_previous" /
                          "no_previous"
      previous_cycle:     the previous same-variant+station+horizon
                          issuance's HRRR cycle (for comparison)
  backtest/archive_prospective_audit_summary.json
    Counts and distributions.

This module READS and APPENDS to a classification file; it never
modifies prospective_forecasts.jsonl itself.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"
CLASSIFIED_PATH = ROOT / "data" / "experimental_archive_classified.jsonl"
SUMMARY_PATH = ROOT / "backtest" / "archive_prospective_audit_summary.json"


def _parse_iso(iso: str) -> datetime:
    t = datetime.fromisoformat(iso)
    return t


def classify_record(row: dict, previous_cycle: Optional[str]) -> dict:
    """Return the audit annotations for one archive record.

    previous_cycle: the HRRR init cycle of the previous same
    (variant, station, horizon) record, or None.
    """
    status: str
    input_age_hours: Optional[float] = None
    try:
        iu = _parse_iso(row["issuance_utc"])
        vs = _parse_iso(row["valid_start_utc"])
        ve = _parse_iso(row["valid_end_utc"])
    except (KeyError, ValueError):
        return {
            "prospective_status": "unparseable",
            "input_age_hours":    None,
            "update_novelty":     "no_previous" if previous_cycle is None else "indeterminate",
            "previous_cycle":     previous_cycle,
        }

    # Prospective classification
    # strictly_prospective: entire valid window after issuance
    # in_period:            valid window straddles issuance time
    # historical_replay:    entire valid window ended at or before issuance
    if vs >= iu:
        status = "strictly_prospective"
    elif ve <= iu:
        status = "historical_replay"
    else:
        status = "in_period"

    model_inits = row.get("model_inits") or {}
    parsed_inits: Dict[str, datetime] = {}
    for model, iso in model_inits.items():
        if iso is None:
            continue
        try:
            parsed_inits[model] = _parse_iso(iso)
        except ValueError:
            continue
    if parsed_inits:
        earliest = min(parsed_inits.values())
        input_age_hours = (iu - earliest).total_seconds() / 3600

    current_hrrr = model_inits.get("hrrr")
    if previous_cycle is None:
        novelty = "no_previous"
    elif current_hrrr == previous_cycle:
        novelty = "same_cycle_as_previous"
    else:
        novelty = "fresh_cycle"

    return {
        "prospective_status": status,
        "input_age_hours":    round(input_age_hours, 3) if input_age_hours is not None else None,
        "update_novelty":     novelty,
        "previous_cycle":     previous_cycle,
    }


def run() -> dict:
    rows: List[dict] = []
    if ARCHIVE_PATH.exists():
        for line in ARCHIVE_PATH.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    # Sort by issuance so update_novelty is computed correctly
    def _key(r):
        try:
            return _parse_iso(r.get("issuance_utc", ""))
        except (TypeError, ValueError):
            return datetime.min
    rows.sort(key=_key)

    prev_cycle_by_group: Dict[tuple, Optional[str]] = {}
    classified: List[dict] = []
    counts = defaultdict(int)
    novelty_counts = defaultdict(int)
    input_age_buckets = defaultdict(int)
    variants = defaultdict(int)

    for row in rows:
        variant = row.get("variant_id") or "unknown"
        station = row.get("station_id") or "unknown"
        horizon = row.get("horizon_name") or "unknown"
        group = (variant, station, horizon)
        prev = prev_cycle_by_group.get(group)
        audit = classify_record(row, prev)
        classified.append({**row, "audit": audit})
        counts[audit["prospective_status"]] += 1
        novelty_counts[audit["update_novelty"]] += 1
        variants[variant] += 1
        iah = audit["input_age_hours"]
        if iah is not None:
            # buckets: <3, 3-6, 6-9, 9-12, 12+
            if iah < 3:
                bucket = "0-3h"
            elif iah < 6:
                bucket = "3-6h"
            elif iah < 9:
                bucket = "6-9h"
            elif iah < 12:
                bucket = "9-12h"
            else:
                bucket = "12h+"
            input_age_buckets[bucket] += 1
        # Update previous cycle
        hrrr_init = (row.get("model_inits") or {}).get("hrrr")
        if hrrr_init is not None:
            prev_cycle_by_group[group] = hrrr_init

    # Write classified JSONL (overwrite each run: it's a derivative)
    CLASSIFIED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CLASSIFIED_PATH.open("w") as f:
        for row in classified:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "n_total":             len(rows),
        "prospective_status":  dict(counts),
        "update_novelty":      dict(novelty_counts),
        "input_age_buckets":   dict(input_age_buckets),
        "variants":            dict(variants),
        "paths": {
            "archive":    str(ARCHIVE_PATH.relative_to(ROOT)),
            "classified": str(CLASSIFIED_PATH.relative_to(ROOT)),
            "summary":    str(SUMMARY_PATH.relative_to(ROOT)),
        },
        "notes": [
            "strictly_prospective: valid_start > issuance",
            "in_period:            issuance inside [valid_start, valid_end]",
            "historical_replay:    valid_end <= issuance (not prospective)",
            "update_novelty computed over sorted-by-issuance stream "
                "per (variant, station, horizon)",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[audit] wrote {CLASSIFIED_PATH.name} and {SUMMARY_PATH.name}")
    print(f"\n== Prospective-status distribution ==")
    for s, n in sorted(counts.items()):
        print(f"  {s:>22s}: {n}")
    print(f"\n== Update-novelty distribution ==")
    for s, n in sorted(novelty_counts.items()):
        print(f"  {s:>22s}: {n}")
    print(f"\n== Input-age buckets (issuance − earliest input init) ==")
    for b in ("0-3h", "3-6h", "6-9h", "9-12h", "12h+"):
        print(f"  {b:>5s}: {input_age_buckets.get(b, 0)}")
    return summary


if __name__ == "__main__":
    run()

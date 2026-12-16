"""
nexrad_batch_pilot.py — run the NEXRAD nowcast pilot across many
historical issuance times in a single workflow invocation.

Directive (latest) #4: "Expand radar verification across at least 30
distinct historical precipitation events... Include dry periods and
false alarms."

Approach:
  - Load an events file (one line per event: "YYYY-MM-DDTHH:MM\ttag")
    where `tag` is a free-form label (e.g., "convective", "stratiform",
    "dry"). Lines starting with '#' are comments.
  - For each event, call nexrad_pilot.main() programmatically with that
    issuance timestamp. Each call appends to the shared
    backtest/nexrad_pilot_results.jsonl.
  - Share the per-day S3 listing cache across events on the same UTC
    day to avoid redundant list_objects_v2 calls.

Default events list bundled in backtest/radar_events.tsv when no
--events arg given.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVENTS = ROOT / "backtest" / "radar_events.tsv"


def _load_events(path: Path) -> list[tuple[str, str]]:
    """Return list of (issuance_iso, tag) from a tab-separated file."""
    events: list[tuple[str, str]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 1:
            continue
        issuance = parts[0]
        tag = parts[1] if len(parts) > 1 else ""
        events.append((issuance, tag))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=str(DEFAULT_EVENTS))
    ap.add_argument("--max-events", type=int, default=None,
                    help="cap the number of events processed (dev shortcut)")
    args = ap.parse_args()

    events = _load_events(Path(args.events))
    if args.max_events:
        events = events[: args.max_events]
    print(f"[batch_pilot] loaded {len(events)} events from {args.events}")

    start = datetime.now(timezone.utc)
    successes, failures = 0, 0
    per_event_outcomes = []
    for i, (iss, tag) in enumerate(events, start=1):
        print(f"\n{'='*70}")
        print(f"[batch_pilot] event {i}/{len(events)}: issuance={iss} tag={tag}")
        print(f"{'='*70}")
        # Run as subprocess so each event gets a clean pysteps import
        # and we don't carry state across events.
        rc = subprocess.run(
            [sys.executable, "-m", "backtest.nexrad_pilot",
              "--issuance", iss],
            check=False,
        ).returncode
        per_event_outcomes.append({"issuance": iss, "tag": tag, "rc": rc})
        if rc == 0:
            successes += 1
        else:
            failures += 1

    elapsed = (datetime.now(timezone.utc) - start).total_seconds()
    summary = {
        "started_utc":   start.isoformat(),
        "n_events":      len(events),
        "n_success":     successes,
        "n_failure":     failures,
        "elapsed_s":     round(elapsed, 1),
        "per_event":     per_event_outcomes,
    }
    OUT = ROOT / "backtest" / "nexrad_batch_pilot_runs.jsonl"
    with open(OUT, "a") as fp:
        fp.write(json.dumps(summary) + "\n")
    print(f"\n[batch_pilot] DONE in {elapsed:.1f}s: "
          f"{successes} ok, {failures} failed")
    print(f"[batch_pilot] summary appended to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

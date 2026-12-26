"""
engine/run_verification.py — operational nowcast verification runner.

Scheduled every hour on Hetzner. For each archived nowcast issuance in
the last 3-6 hours (window chosen so the full 180-min forecast horizon
has definitely elapsed and observations exist), this runner:

  1. Reads the archived nowcast payload from data/nowcast_archive/
  2. Fetches observed MRMS reflectivity at FTCY for the matching window
     via engine.mrms_fetch.recent_composite_reflectivity
  3. Builds an observed series (valid_utc, dbz_at_ftcy, precip_last_hour_in)
  4. Calls engine.nowcast_verification.score_issuance
  5. Appends the scoring record to data/nowcast_verification.jsonl
     (idempotent — same issuance_utc = no duplicate record)
  6. Regenerates data/nowcast_verification_summary.json
  7. Prunes archive entries older than 30 days

Separate from live nowcast issuance so verification failures can't
block or slow operational forecasting.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCHIVE_DIR          = ROOT / "data" / "nowcast_archive"
VERIFICATION_PATH    = ROOT / "data" / "nowcast_verification.jsonl"
SUMMARY_PATH         = ROOT / "data" / "nowcast_verification_summary.json"

# Only score issuances whose 180-min forecast window has fully elapsed
# AND whose age is within the retention window.
MIN_AGE_HOURS = 3.5
MAX_AGE_HOURS = 6.0
# Prune archive entries older than this.
ARCHIVE_RETENTION_DAYS = 30


def load_scored_issuances() -> set[str]:
    """Return the set of issuance_utc strings already scored, so we
    don't double-score the same issuance across runs."""
    scored = set()
    if not VERIFICATION_PATH.exists():
        return scored
    for line in VERIFICATION_PATH.open():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        iss = r.get("issuance_utc")
        if iss:
            scored.add(iss)
    return scored


def eligible_archives(now_utc: datetime) -> list[Path]:
    """Return archive files in the [MIN_AGE_HOURS, MAX_AGE_HOURS] window."""
    if not ARCHIVE_DIR.exists():
        return []
    oldest = now_utc - timedelta(hours=MAX_AGE_HOURS)
    newest = now_utc - timedelta(hours=MIN_AGE_HOURS)
    out = []
    for day_dir in sorted(ARCHIVE_DIR.iterdir()):
        if not day_dir.is_dir():
            continue
        for f in sorted(day_dir.glob("live_nowcast_*.json")):
            # Filename looks like live_nowcast_20261226T143600Z.json
            try:
                stem = f.stem.replace("live_nowcast_", "")
                dt = datetime.strptime(stem, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if oldest <= dt <= newest:
                out.append(f)
    return out


def fetch_observed_series(issuance_utc: datetime, horizon_min: int = 180) -> list[dict]:
    """Fetch observed dBZ-at-FTCY frames from [issuance, issuance + horizon + 20min].

    Falls back gracefully if MRMS isn't reachable — returns [] and the
    scorer records it as 'no observed frames available'.
    """
    try:
        import numpy as np
        from engine import mrms_fetch
    except ImportError:
        return []

    # We need ~ horizon_min / 10 frames covering issuance -> issuance + horizon + 20min
    # mrms_fetch.recent_composite_reflectivity takes a now_utc anchor and
    # pulls `num_frames` frames ending near that anchor. We call it once
    # with the "now" set to issuance + horizon, pulling horizon/10 + 2 frames.
    anchor = issuance_utc + timedelta(minutes=horizon_min + 10)
    num_frames = horizon_min // 10 + 3
    try:
        frames = mrms_fetch.recent_composite_reflectivity(
            now_utc=anchor,
            num_frames=num_frames,
            cadence_min=10,
            lat=mrms_fetch._default_lat() if hasattr(mrms_fetch, "_default_lat") else 39.95,
            lon=mrms_fetch._default_lon() if hasattr(mrms_fetch, "_default_lon") else -84.94,
            box_km=50,  # small box, we only need the FTCY pixel
        )
    except Exception as e:
        print(f"[verify] mrms fetch failed for {issuance_utc}: {e}", file=sys.stderr)
        return []

    observed = []
    for f in frames:
        R = f["reflectivity_dbz"]
        i, j = f["ftcy_grid_index"]
        H, W = R.shape
        raw = float(R[i, j]) if 0 <= i < H and 0 <= j < W else None
        # Clean the GRIB nodata sentinel
        if raw is not None and raw < -98:
            raw = None
        import math
        if raw is not None and not math.isfinite(raw):
            raw = None
        if raw is None:
            continue  # missing coverage, can't score
        observed.append({
            "valid_utc": f["valid_utc"],
            "dbz_at_ftcy": raw,
            "precip_last_hour_in": None,
        })
    return observed


def prune_archive(now_utc: datetime) -> int:
    """Delete archive files older than ARCHIVE_RETENTION_DAYS."""
    if not ARCHIVE_DIR.exists():
        return 0
    cutoff = now_utc - timedelta(days=ARCHIVE_RETENTION_DAYS)
    removed = 0
    for day_dir in list(ARCHIVE_DIR.iterdir()):
        if not day_dir.is_dir():
            continue
        try:
            day_dt = datetime.strptime(day_dir.name, "%Y%m%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if day_dt < cutoff:
            shutil.rmtree(day_dir)
            removed += 1
    return removed


def main() -> int:
    from engine import nowcast_verification
    now = datetime.now(timezone.utc)

    scored = load_scored_issuances()
    archives = eligible_archives(now)

    print(f"[verify] now={now.isoformat()}")
    print(f"[verify] already scored: {len(scored)}")
    print(f"[verify] eligible archives in [{MIN_AGE_HOURS}, {MAX_AGE_HOURS}] h: {len(archives)}")

    new_records = []
    for archive in archives:
        try:
            nowcast = json.loads(archive.read_text())
        except (OSError, json.JSONDecodeError) as e:
            print(f"[verify] skip {archive.name}: {e}", file=sys.stderr)
            continue
        iss = nowcast.get("issuance_utc")
        if not iss or iss in scored:
            continue
        if nowcast.get("status") != "ok":
            # Still score — it's a "we didn't forecast" record
            rec = {
                "issuance_utc": iss,
                "verified_at":  now.isoformat(),
                "event_class":  None,
                "actual_event": None,
                "predicted_event": False,
                "nowcast_status": nowcast.get("status"),
                "nowcast_reason": nowcast.get("reason"),
                "notes": "nowcast unavailable this issuance",
            }
            nowcast_verification.append_record(rec)
            new_records.append(rec)
            continue

        iss_dt = datetime.fromisoformat(iss.replace("Z", "+00:00"))
        horizon = max((f.get("lead_min", 180) for f in nowcast.get("forecast_frames", [])),
                      default=180)
        observed = fetch_observed_series(iss_dt, horizon_min=horizon)
        record = nowcast_verification.score_issuance(nowcast, observed)
        nowcast_verification.append_record(record)
        new_records.append(record)
        print(f"[verify] scored {iss}: {record.get('event_class')}, "
              f"n_obs={record.get('sample_size')}")

    # Regenerate summary from the full record set
    all_records = nowcast_verification.load_all_records()
    summary = nowcast_verification.summarize(all_records)
    nowcast_verification.write_summary(summary)
    print(f"[verify] summary: n={summary.get('n_records')}, "
          f"POD={summary.get('detection_rate_POD')}, "
          f"FAR={summary.get('false_alarm_rate_FAR')}, "
          f"CSI={summary.get('critical_success_index_CSI')}, "
          f"false_dry_assurances={summary.get('false_dry_assurances')}")

    pruned = prune_archive(now)
    if pruned:
        print(f"[verify] pruned {pruned} archive day-dirs older than {ARCHIVE_RETENTION_DAYS}d")

    print(f"[verify] added {len(new_records)} new scoring records this run")
    return 0


if __name__ == "__main__":
    sys.exit(main())

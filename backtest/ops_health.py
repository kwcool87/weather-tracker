"""Operational health dashboard.

Addresses the reliability directive: "Add an operational health
dashboard showing the last successful run, last failure, data
freshness and current status of each forecast component."

Writes backtest/ops_health_summary.json and prints a readable table.
Pure read-only; no network. Powers the weather app's "current status"
panel and the terminal check-in used by workflows.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
PROSPECTIVE_ARCHIVE = ROOT / "data" / "prospective_forecasts.jsonl"
LIVE_FORECASTS = ROOT / "data" / "forecasts.json"
LIVE_ACTUALS = ROOT / "data" / "actuals.json"
MRMS_DIR = ROOT / "backtest" / "data" / "observations" / "mrms_hourly"
IEM_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
NBM_DIR = ROOT / "backtest" / "data" / "nbm"
SUMMARY_PATH = ROOT / "backtest" / "ops_health_summary.json"

STALE_MINUTES = {
    "live_tracker":        90,   # weather-fetch cron ~hourly
    "prospective_engine":   6 * 60,  # engine issuance 4×/day
    "prospective_opwin":    6 * 60,
    "prospective_spatial":  6 * 60,
    "mrms":                48 * 60,  # daily acquisition
    "iem":                 48 * 60,
    "nbm":                 48 * 60,
}


def _parse_iso(iso: str) -> Optional[datetime]:
    try:
        t = datetime.fromisoformat(iso)
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t
    except (TypeError, ValueError):
        return None


def _latest_jsonl_timestamp(path: Path, ts_field: str) -> Optional[datetime]:
    """Walk a .jsonl file, return the newest value under ts_field."""
    if not path.exists():
        return None
    newest: Optional[datetime] = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = _parse_iso(r.get(ts_field))
        if t is not None and (newest is None or t > newest):
            newest = t
    return newest


def _latest_dir_timestamp(directory: Path, ts_field: str) -> Optional[datetime]:
    """Max ts_field across all .jsonl files in directory."""
    if not directory.exists():
        return None
    newest: Optional[datetime] = None
    for p in directory.glob("*.jsonl"):
        t = _latest_jsonl_timestamp(p, ts_field)
        if t is not None and (newest is None or t > newest):
            newest = t
    return newest


def _status_bucket(latest_utc: Optional[datetime], stale_minutes: int,
                     now_utc: datetime) -> Tuple[str, Optional[float]]:
    if latest_utc is None:
        return "NO_DATA", None
    age_min = (now_utc - latest_utc).total_seconds() / 60
    if age_min < 0:
        return "FRESH", age_min
    if age_min <= stale_minutes:
        return "FRESH", age_min
    if age_min <= stale_minutes * 3:
        return "STALE", age_min
    return "MISSING", age_min


def component_health(now_utc: Optional[datetime] = None) -> dict:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)

    components: Dict[str, dict] = {}

    # 1. Live tracker — use data/meta.json's last_run (set by weather-fetch
    # at the end of each run). Fall back to the latest logged_date in
    # data/forecasts.json if meta.json is missing.
    live_t = None
    meta_path = ROOT / "data" / "meta.json"
    if meta_path.exists():
        try:
            meta = json.load(meta_path.open())
            live_t = _parse_iso(meta.get("last_run"))
        except (json.JSONDecodeError, OSError):
            pass
    if live_t is None and LIVE_FORECASTS.exists():
        try:
            rows = json.load(LIVE_FORECASTS.open())
        except (json.JSONDecodeError, OSError):
            rows = []
        latest_date = None
        for r in rows:
            d = r.get("logged_date")
            if d is not None and (latest_date is None or d > latest_date):
                latest_date = d
        if latest_date is not None:
            live_t = _parse_iso(f"{latest_date}T12:00:00+00:00")
    status, age = _status_bucket(live_t, STALE_MINUTES["live_tracker"], now_utc)
    components["live_tracker"] = {
        "last_ok_utc":  live_t.isoformat() if live_t else None,
        "age_minutes":  round(age, 1) if age is not None else None,
        "status":       status,
        "source":       str(LIVE_FORECASTS.relative_to(ROOT)),
    }

    # 2-4. Prospective variants
    pros_latest_by_variant: Dict[str, datetime] = {}
    if PROSPECTIVE_ARCHIVE.exists():
        for line in PROSPECTIVE_ARCHIVE.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            variant = r.get("variant_id") or "unknown"
            t = _parse_iso(r.get("issuance_utc"))
            if t is None:
                continue
            if variant not in pros_latest_by_variant or t > pros_latest_by_variant[variant]:
                pros_latest_by_variant[variant] = t
    variant_to_component = {
        "op_window_hrrr_cal":           "prospective_opwin",
        "rich_spatial_point_only":      "prospective_spatial",
        "rich_spatial_point_plus_fractions": "prospective_spatial",
        "rich_spatial_point_plus_footprint": "prospective_spatial",
        "integrated_engine_v1_full":    "prospective_engine",
        "integrated_engine_v1_degraded_noens":     "prospective_engine",
        "integrated_engine_v1_degraded_nospatial": "prospective_engine",
    }
    comp_latest: Dict[str, Optional[datetime]] = defaultdict(lambda: None)
    for variant, t in pros_latest_by_variant.items():
        comp = variant_to_component.get(variant)
        if comp is None:
            continue
        if comp_latest[comp] is None or t > comp_latest[comp]:
            comp_latest[comp] = t
    for comp in ("prospective_engine", "prospective_opwin", "prospective_spatial"):
        t = comp_latest[comp]
        status, age = _status_bucket(t, STALE_MINUTES[comp], now_utc)
        components[comp] = {
            "last_ok_utc":  t.isoformat() if t else None,
            "age_minutes":  round(age, 1) if age is not None else None,
            "status":       status,
            "source":       f"{PROSPECTIVE_ARCHIVE.relative_to(ROOT)} (variants mapped to {comp})",
        }

    # 5. MRMS (observations/mrms_hourly/*)
    mrms_t = _latest_dir_timestamp(MRMS_DIR, "hour_utc")
    status, age = _status_bucket(mrms_t, STALE_MINUTES["mrms"], now_utc)
    components["mrms"] = {
        "last_ok_utc":  mrms_t.isoformat() if mrms_t else None,
        "age_minutes":  round(age, 1) if age is not None else None,
        "status":       status,
        "source":       str(MRMS_DIR.relative_to(ROOT)),
    }

    # 6. IEM ASOS hourly (observations/iem_asos_hourly/*)
    iem_t = _latest_dir_timestamp(IEM_DIR, "valid_utc")
    status, age = _status_bucket(iem_t, STALE_MINUTES["iem"], now_utc)
    components["iem"] = {
        "last_ok_utc":  iem_t.isoformat() if iem_t else None,
        "age_minutes":  round(age, 1) if age is not None else None,
        "status":       status,
        "source":       str(IEM_DIR.relative_to(ROOT)),
    }

    # 7. NBM (backtest/data/nbm/*)
    nbm_t = _latest_dir_timestamp(NBM_DIR, "valid_datetime")
    status, age = _status_bucket(nbm_t, STALE_MINUTES["nbm"], now_utc)
    components["nbm"] = {
        "last_ok_utc":  nbm_t.isoformat() if nbm_t else None,
        "age_minutes":  round(age, 1) if age is not None else None,
        "status":       status,
        "source":       str(NBM_DIR.relative_to(ROOT)),
    }

    overall = "OK"
    missing = [k for k, v in components.items() if v["status"] == "MISSING"]
    stale = [k for k, v in components.items() if v["status"] == "STALE"]
    no_data = [k for k, v in components.items() if v["status"] == "NO_DATA"]
    if missing or no_data:
        overall = "DEGRADED"
    elif stale:
        overall = "STALE"

    return {
        "generated_at":  now_utc.isoformat(),
        "overall":       overall,
        "components":    components,
        "flagged": {
            "missing":  missing,
            "stale":    stale,
            "no_data":  no_data,
        },
    }


def run() -> dict:
    health = component_health()
    SUMMARY_PATH.write_text(json.dumps(health, indent=2))
    print(f"=== Ops Health ({health['generated_at']}) — overall: {health['overall']} ===")
    print(f"{'component':<22s} {'status':<8s} {'age_min':>10s}  {'last_ok_utc':<28s}")
    for name, c in health["components"].items():
        age = c["age_minutes"]
        print(f"{name:<22s} {c['status']:<8s} "
               f"{age if age is not None else '    —':>10}  "
               f"{c['last_ok_utc'] or '—':<28s}")
    if health["flagged"]["missing"]:
        print(f"\nMISSING (data > 3× stale window): {health['flagged']['missing']}")
    if health["flagged"]["stale"]:
        print(f"STALE   (data > 1× stale window): {health['flagged']['stale']}")
    if health["flagged"]["no_data"]:
        print(f"NO_DATA (nothing archived)      : {health['flagged']['no_data']}")
    return health


if __name__ == "__main__":
    run()

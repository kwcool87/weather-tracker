"""Framework-enforced snowfall forecasting verification.

Directive #6: "Begin actual forecasting experiments with the acquired
winter 2025-26 data. ... Develop and verify snowfall accumulation,
precipitation type, rain-to-snow transitions and probabilistic winter
precipitation forecasts."

This module ports the existing snowfall_driver to the shared
scientific_verification framework:
  - MatchedSample per (station, target_date) with:
      v1_drybulb_in :  snowfall forecast using 2m-T-only SLR
      v2_wetbulb_in :  snowfall forecast using wet-bulb-aware SLR
      observed_in   :  observed daily snowfall (inches)
  - require_integrity_ok before scoring
  - calendar_day_block_bootstrap for CSI(≥0.1") difference CIs
  - Event-count transparency: skip CSI comparisons when there are
    too few events (<5) rather than emitting noisy numbers.

Comparisons:
  Variant A = v1 (dry-bulb SLR)
  Variant B = v2 (wet-bulb SLR)
  Baseline  = climatology (forecast 0 every day — the dry-year null)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.data_partitions import partition_of_month
from backtest.snowfall import (
    daily_snowfall_in, classify_precip_type, classify_precip_type_wetbulb,
)
from backtest.scientific_verification import (
    MatchedSample,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    source_availability_utc,
)

ET = ZoneInfo("America/Indiana/Indianapolis")
MM_TO_IN = 0.0393700787
EVENT_THRESHOLD_IN = 0.1
MIN_EVENTS_FOR_CSI_BOOT = 5
STATIONS = ("CMH", "DAY", "IND", "SPI", "FTCY")

ROOT = Path(__file__).resolve().parent.parent
OBS_DIR = ROOT / "backtest" / "data" / "observations"
SUMMARY_PATH = ROOT / "backtest" / "snowfall_framework_summary.json"


# -----------------------------------------------------------------------------
# Obs loading
# -----------------------------------------------------------------------------

def _load_obs_daily_snow(station: str) -> Dict[str, float]:
    """Return {local_date: observed snow (inches)} from the IEM store."""
    p = OBS_DIR / f"{station}.jsonl"
    if not p.exists():
        return {}
    out: Dict[str, float] = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        d = r.get("date") or r.get("observation_date")
        if not d:
            continue
        snow = r.get("snow_in")
        if snow is None:
            continue
        try:
            out[str(d)] = float(snow)
        except (TypeError, ValueError):
            pass
    return out


# -----------------------------------------------------------------------------
# Sample building
# -----------------------------------------------------------------------------

def _hrrr_records_by_station(archive: List[dict]) -> Dict[str, List[dict]]:
    """Return {station: [records...]} filtered to APCP/TMP/DPT."""
    out: Dict[str, List[dict]] = defaultdict(list)
    for r in archive:
        if r.get("variable") not in ("APCP_srf", "TMP_2m", "DPT_2m"):
            continue
        station = r.get("station_id")
        if station is None:
            continue
        out[station].append(r)
    return out


def build_samples() -> List[MatchedSample]:
    archive = load_archive("hrrr")
    per_station = _hrrr_records_by_station(archive)

    station_obs: Dict[str, Dict[str, float]] = {}
    for sid in STATIONS:
        station_obs[sid] = _load_obs_daily_snow(sid)

    samples: List[MatchedSample] = []
    for station, records in per_station.items():
        if station not in STATIONS:
            continue
        obs = station_obs.get(station, {})
        # daily_snowfall_in groups by (station, init) and produces per-day
        # snow_in totals. Run once with drybulb, once with wetbulb classifier.
        try:
            per_init_days_v1 = daily_snowfall_in(records,
                                                   classifier=classify_precip_type)
            per_init_days_v2 = daily_snowfall_in(records,
                                                   classifier=classify_precip_type_wetbulb)
        except Exception as e:
            print(f"[snowfall-fw] {station}: daily_snowfall_in failed: {e}")
            continue

        # Each (station, init) has multiple days; pair each with obs
        for (st, init_iso), days_v1 in per_init_days_v1.items():
            if st != station:
                continue
            days_v2 = per_init_days_v2.get((st, init_iso), {})
            init_utc = datetime.fromisoformat(init_iso)
            if init_utc.tzinfo is None:
                init_utc = init_utc.replace(tzinfo=timezone.utc)
            for target_date, d1 in days_v1.items():
                v1 = d1.get("snow_in", 0.0)
                v2 = days_v2.get(target_date, {}).get("snow_in", 0.0)
                observed = obs.get(target_date)
                if observed is None:
                    continue
                issuance_utc = source_availability_utc("hrrr", init_utc)
                y, m, d = (int(x) for x in target_date.split("-"))
                day_start_local = datetime(y, m, d, 0, 0, tzinfo=ET)
                valid_start = day_start_local.astimezone(timezone.utc)
                valid_end = valid_start + timedelta(hours=24)
                samples.append(MatchedSample(
                    issuance_utc=issuance_utc,
                    station=station,
                    target_date=f"{target_date}:init{init_utc.strftime('%Y%m%d%H')}",
                    valid_start_utc=valid_start,
                    valid_end_utc=valid_end,
                    forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
                    source_inits={"hrrr": init_utc},
                    predictions={
                        "v1_drybulb_in": float(v1),
                        "v2_wetbulb_in": float(v2),
                        "climatology_zero": 0.0,
                    },
                    observed=float(observed),
                    partition=partition_of_month(target_date[:7]),
                    hourly_complete=True,
                    meta={"observed_snow_in": float(observed),
                           "local_target_date": target_date},
                ))
    return samples


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def _mae_of(variant: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        vals = [abs(s.predictions[variant] - s.observed) for s in subs]
        if not vals:
            raise ValueError("no samples")
        return mean(vals)
    return _fn


def _csi_at(variant: str, T: float
             ) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        tp = fp = fn = 0
        for s in subs:
            f = s.predictions[variant] >= T
            o = s.observed >= T
            if f and o: tp += 1
            elif f and not o: fp += 1
            elif not f and o: fn += 1
        denom = tp + fp + fn
        return tp / denom if denom else 0.0
    return _fn


def _neg(fn):
    def _f(subs):
        return -fn(subs)
    return _f


def _count_events(subs: List[MatchedSample], T: float) -> int:
    return sum(1 for s in subs if s.observed >= T)


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def _summarize(subs: List[MatchedSample]) -> dict:
    if not subs:
        return {"skip_reason": "no samples"}
    entry: dict = {
        "n_samples":       len(subs),
        "event_count_01":  _count_events(subs, 0.1),
        "event_count_05":  _count_events(subs, 0.5),
        "event_count_10":  _count_events(subs, 1.0),
        "variants":        {},
    }
    for variant in ("v1_drybulb_in", "v2_wetbulb_in", "climatology_zero"):
        mae_val = _mae_of(variant)(subs)
        entry["variants"][variant] = {
            "mae_in": round(mae_val, 4),
            "csi_01": round(_csi_at(variant, 0.1)(subs), 4),
            "csi_05": round(_csi_at(variant, 0.5)(subs), 4),
        }

    # v1 vs v2 CSI(≥0.1") paired bootstrap, iff enough events
    if entry["event_count_01"] >= MIN_EVENTS_FOR_CSI_BOOT:
        boot_csi = calendar_day_block_bootstrap(
            subs, _neg(_csi_at("v2_wetbulb_in", 0.1)),
            _neg(_csi_at("v1_drybulb_in", 0.1)),
            block_days=1, n_boot=1000, seed=20261217,
        )
        entry["v2_vs_v1_csi01"] = {
            "point_diff":       round(boot_csi.get("point_diff"), 4) if boot_csi.get("point_diff") is not None else None,
            "ci_lo":            round(boot_csi.get("ci_lo"), 4) if boot_csi.get("ci_lo") is not None else None,
            "ci_hi":            round(boot_csi.get("ci_hi"), 4) if boot_csi.get("ci_hi") is not None else None,
            "ci_excludes_zero": bool(boot_csi.get("ci_excludes_zero")),
        }
    else:
        entry["v2_vs_v1_csi01"] = {
            "skip_reason": f"only {entry['event_count_01']} obs events ≥0.1"
                            f" (need ≥{MIN_EVENTS_FOR_CSI_BOOT})",
        }

    # MAE paired bootstrap v1 vs v2
    boot_mae = calendar_day_block_bootstrap(
        subs, _mae_of("v1_drybulb_in"), _mae_of("v2_wetbulb_in"),
        block_days=1, n_boot=1000, seed=20261217,
    )
    entry["v1_vs_v2_mae"] = {
        "point_diff":       round(boot_mae.get("point_diff"), 5) if boot_mae.get("point_diff") is not None else None,
        "ci_lo":            round(boot_mae.get("ci_lo"), 5) if boot_mae.get("ci_lo") is not None else None,
        "ci_hi":            round(boot_mae.get("ci_hi"), 5) if boot_mae.get("ci_hi") is not None else None,
        "ci_excludes_zero": bool(boot_mae.get("ci_excludes_zero")),
    }

    return entry


def run() -> dict:
    samples = build_samples()
    print(f"[snowfall-fw] samples: {len(samples)}")
    if not samples:
        return {}
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[snowfall-fw] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)

    summary: dict = {
        "event_threshold_in": EVENT_THRESHOLD_IN,
        "min_events_for_csi_boot": MIN_EVENTS_FOR_CSI_BOOT,
        "n_samples_total":    len(samples),
        "partitions":         {},
        "pooled":             _summarize(samples),
    }
    for part, subs in by_partition.items():
        summary["partitions"][part] = _summarize(subs)

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[snowfall-fw] wrote {SUMMARY_PATH.name}")

    for scope, entry in [("POOLED", summary["pooled"])] + list(summary["partitions"].items()):
        if "skip_reason" in entry:
            print(f"== {scope}: SKIP")
            continue
        print(f"\n== {scope} (n={entry['n_samples']}, "
               f"events≥0.1={entry['event_count_01']}, "
               f"≥0.5={entry['event_count_05']}, "
               f"≥1.0={entry['event_count_10']}) ==")
        for variant, m in entry["variants"].items():
            print(f"  {variant:>22s}: MAE={m['mae_in']:.4f}  "
                   f"CSI≥0.1={m['csi_01']}  CSI≥0.5={m['csi_05']}")
        if "skip_reason" in entry.get("v2_vs_v1_csi01", {}):
            print(f"  v2 vs v1 CSI≥0.1: {entry['v2_vs_v1_csi01']['skip_reason']}")
        else:
            c = entry["v2_vs_v1_csi01"]
            star = "YES" if c["ci_excludes_zero"] else "no"
            print(f"  v2 vs v1 CSI≥0.1: Δ={c['point_diff']}  "
                   f"CI [{c['ci_lo']}, {c['ci_hi']}]  excl 0: {star}")
        m_ci = entry["v1_vs_v2_mae"]
        star = "YES" if m_ci["ci_excludes_zero"] else "no"
        print(f"  v1 vs v2 MAE:     Δ={m_ci['point_diff']}  "
               f"CI [{m_ci['ci_lo']}, {m_ci['ci_hi']}]  excl 0: {star}")
    return summary


if __name__ == "__main__":
    run()

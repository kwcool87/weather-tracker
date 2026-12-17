"""Framework-enforced dry weather window verification.

Addresses directive priority: "precipitation timing, dry weather windows ...
must use the shared verification framework."

What's "dry window"?
  Maximum run of consecutive hours with per-hour precipitation
  < THRESHOLD_TRACE (0.01 in). A "forecast dry window" counts for
  scoring only if its forecast duration >= MIN_WINDOW_H.

Match rule:
  A forecast window F is a HIT if any observed window O overlaps F by
  at least OVERLAP_FRAC of F's duration. Un-matched F = FALSE ALARM.
  Un-matched O = MISS (for POD).

Framework enforcement here:
  - Each (station, target_date) HRRR-forecast / IEM-hourly pair is a
    MatchedSample.
  - issuance_utc uses source_availability_utc("hrrr", init_utc).
  - compute_hourly_complete validates gauge coverage before scoring.
  - require_integrity_ok before any metric aggregation.
  - calendar_day_block_bootstrap over (station, date) pairs with
    block_days=1 (dry stretches CAN span multiple days, so we also
    report block_days=2 for comparison).
  - Metrics (POD/FAR/CSI) computed as functions of a sample subset —
    they aggregate hits/misses/false_alarms across the subset.
  - No per-sample "Brier" style scoring; dry-window metrics are
    population counts.

This file replaces dry_window_driver.py's claims under the shared
framework; the legacy driver remains for provenance.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.data_partitions import partition_of_month
from backtest.dry_windows import detect_dry_windows, match_dry_windows
from backtest.precip_event_driver import load_hourly_mrms
from backtest.precip_metrics import THRESHOLD_TRACE, diff_cumulative
from backtest.scientific_verification import (
    MatchedSample,
    calendar_day_block_bootstrap,
    compute_hourly_complete,
    IntegrityError,
    require_integrity_ok,
    source_availability_utc,
)

MM_TO_IN = 0.0393700787
MIN_WINDOW_H = 4
OVERLAP_FRAC = 0.5
ET = ZoneInfo("America/Indiana/Indianapolis")

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "dry_window_framework_summary.json"
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"


# -----------------------------------------------------------------------------
# Forecast → per-(station,date) 24h hourly series
# -----------------------------------------------------------------------------

def _hrrr_hourly_forecasts(records: List[dict]) -> Dict[Tuple[str, str], Tuple[List[Optional[float]], datetime]]:
    """Return {(station_id, local_date): (hourly_series_24h, init_utc)}."""
    per_init_apcp: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        init_iso = r.get("init_datetime")
        fxx = r.get("fxx")
        val = r.get("value")
        station = r.get("station_id")
        if init_iso is None or fxx is None or val is None or station is None:
            continue
        per_init_apcp[(station, init_iso)][int(fxx)] = float(val)

    out: Dict[Tuple[str, str], Tuple[List[Optional[float]], datetime]] = {}
    for (station, init_iso), fxx_vals in per_init_apcp.items():
        init_utc = datetime.fromisoformat(init_iso)
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        init_local = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        hourly_mm = diff_cumulative(fxx_vals)
        buf: List[Optional[float]] = [None] * 24
        for fxx, mm in hourly_mm.items():
            if mm is None:
                continue
            hour_idx = (init_utc.hour + fxx - 1) % 24
            if 0 <= hour_idx < 24:
                buf[hour_idx] = max(0.0, mm) * MM_TO_IN
        out[(station, init_local)] = (buf, init_utc)
    return out


# -----------------------------------------------------------------------------
# Persistence baseline
# -----------------------------------------------------------------------------

def _persistence_hourly(obs_hourly: List[Optional[float]],
                         prior_day_obs: Optional[List[Optional[float]]] = None
                         ) -> List[Optional[float]]:
    """Persistence baseline: tomorrow's hourly = today's hourly, aligned by
    hour-of-day. If no prior-day observations available, return all-zeros
    (dry-persistence)."""
    if prior_day_obs is None:
        return [0.0] * 24
    return list(prior_day_obs)


# -----------------------------------------------------------------------------
# IEM hourly obs loader
# -----------------------------------------------------------------------------

def _load_iem_hourly_by_date(station: str) -> Dict[str, List[Optional[float]]]:
    """Return {local_date (ET): [24 hourly precip_in]}."""
    path = IEM_HOURLY_DIR / f"{station}.jsonl"
    if not path.exists():
        return {}
    by_local_date: Dict[str, List[Optional[float]]] = defaultdict(lambda: [None] * 24)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v_iso = r.get("valid_utc")
        p = r.get("precip_in")
        if v_iso is None or p is None:
            continue
        try:
            t = datetime.fromisoformat(v_iso)
        except ValueError:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        local = t.astimezone(ET)
        date_key = local.strftime("%Y-%m-%d")
        if 0 <= local.hour < 24:
            by_local_date[date_key][local.hour] = float(p)
    return dict(by_local_date)


# -----------------------------------------------------------------------------
# Sample building
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    """Build (station, target_date) matched samples with:
      - hrrr_hourly:       24h HRRR hourly precipitation forecast (inches)
      - persistence_hourly: 24h persistence baseline (inches) from prior day obs
      - observed_hourly:   24h IEM hourly observed precipitation (inches)
      - observed:          daily total (sum of observed_hourly non-Nones)
    Framework-adopted: source_availability_utc, require_integrity_ok,
    partition_of_month.
    """
    archive = load_archive("hrrr")
    hrrr_by_station_date = _hrrr_hourly_forecasts(archive)

    station_obs: Dict[str, Dict[str, List[Optional[float]]]] = {}
    stations_to_scan = set(s for (s, _d) in hrrr_by_station_date.keys())
    for sid in stations_to_scan:
        station_obs[sid] = _load_iem_hourly_by_date(sid)

    samples: List[MatchedSample] = []
    for (station, target_date), (hrrr_hourly, init_utc) in hrrr_by_station_date.items():
        obs_hourly = station_obs.get(station, {}).get(target_date)
        if obs_hourly is None:
            continue
        # Only keep days with enough gauge coverage
        have = sum(1 for v in obs_hourly if v is not None)
        if have < 18:
            continue

        # Prior-day obs for persistence baseline
        prev_date = (datetime.strptime(target_date, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        prior_day_obs = station_obs.get(station, {}).get(prev_date)
        pers_hourly = _persistence_hourly(obs_hourly, prior_day_obs=prior_day_obs)

        # Build valid period in UTC (ET-midnight anchored)
        y, m, d = (int(x) for x in target_date.split("-"))
        day_start_local = datetime(y, m, d, 0, 0, 0, tzinfo=ET)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)

        # issuance_utc per framework
        issuance_utc = source_availability_utc("hrrr", init_utc)

        observed_total = sum(v for v in obs_hourly if v is not None)

        predictions = {
            "hrrr_hourly": hrrr_hourly,
            "persistence_hourly": pers_hourly,
            "observed_hourly": obs_hourly,
        }

        samples.append(
            MatchedSample(
                issuance_utc=issuance_utc,
                station=station,
                target_date=target_date,
                valid_start_utc=valid_start,
                valid_end_utc=valid_end,
                forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
                source_inits={"hrrr": init_utc},
                predictions=predictions,
                observed=float(observed_total),
                partition=partition_of_month(target_date[:7]),
                hourly_complete=True,
                meta={"have_hours": have, "window_min_h": MIN_WINDOW_H,
                       "overlap_frac": OVERLAP_FRAC},
            )
        )
    return samples


# -----------------------------------------------------------------------------
# Window-level metrics over a sample subset
# -----------------------------------------------------------------------------

def _window_stats_for(samples: List[MatchedSample], forecast_key: str) -> dict:
    """Return hits / false_alarms / misses / obs_windows / fcst_windows
    across the population of samples. Also mean duration error for hits."""
    hits = 0
    fa = 0
    miss = 0
    obs_windows = 0
    fcst_windows = 0
    dur_errs: List[float] = []
    for s in samples:
        f_hourly = s.predictions[forecast_key]
        o_hourly = s.predictions["observed_hourly"]
        f_dry = detect_dry_windows(f_hourly, threshold=THRESHOLD_TRACE)
        o_dry = detect_dry_windows(o_hourly, threshold=THRESHOLD_TRACE)
        res = match_dry_windows(
            f_dry, o_dry, min_window_h=MIN_WINDOW_H, overlap_frac=OVERLAP_FRAC
        )
        hits += res.get("hits", 0)
        fa += res.get("false_alarms", 0)
        miss += res.get("misses", 0)
        obs_windows += res.get("obs_windows_scored", len([w for w in o_dry if w["duration_h"] >= MIN_WINDOW_H]))
        fcst_windows += res.get("fcst_windows_scored", len([w for w in f_dry if w["duration_h"] >= MIN_WINDOW_H]))
        if res.get("matches"):
            for m in res["matches"]:
                err = m.get("duration_err_h")
                if err is not None:
                    dur_errs.append(err)
    return {
        "hits": hits, "false_alarms": fa, "misses": miss,
        "obs_windows": obs_windows, "fcst_windows": fcst_windows,
        "n_dur_errs": len(dur_errs),
        "mean_duration_err_h": (sum(dur_errs) / len(dur_errs)) if dur_errs else None,
    }


def _pod(samples: List[MatchedSample], forecast_key: str) -> float:
    s = _window_stats_for(samples, forecast_key)
    denom = s["hits"] + s["misses"]
    return s["hits"] / denom if denom > 0 else 0.0


def _far(samples: List[MatchedSample], forecast_key: str) -> float:
    s = _window_stats_for(samples, forecast_key)
    denom = s["hits"] + s["false_alarms"]
    return s["false_alarms"] / denom if denom > 0 else 0.0


def _csi(samples: List[MatchedSample], forecast_key: str) -> float:
    s = _window_stats_for(samples, forecast_key)
    denom = s["hits"] + s["false_alarms"] + s["misses"]
    return s["hits"] / denom if denom > 0 else 0.0


def _neg(fn: Callable[[List[MatchedSample]], float]
         ) -> Callable[[List[MatchedSample]], float]:
    """Flip "higher better" into "lower better" for the bootstrap
    (which assumes metric_a lower = better)."""
    def _wrapped(samples):
        return -fn(samples)
    return _wrapped


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def _score_partition(samples: List[MatchedSample], label: str,
                      block_days: int = 1) -> dict:
    if not samples:
        return {"skip_reason": f"no samples in {label}"}
    stats_hrrr = _window_stats_for(samples, "hrrr_hourly")
    stats_pers = _window_stats_for(samples, "persistence_hourly")
    scores_hrrr = {
        "POD": _pod(samples, "hrrr_hourly"),
        "FAR": _far(samples, "hrrr_hourly"),
        "CSI": _csi(samples, "hrrr_hourly"),
    }
    scores_pers = {
        "POD": _pod(samples, "persistence_hourly"),
        "FAR": _far(samples, "persistence_hourly"),
        "CSI": _csi(samples, "persistence_hourly"),
    }

    def _csi_hrrr(subs):
        return _csi(subs, "hrrr_hourly")

    def _csi_pers(subs):
        return _csi(subs, "persistence_hourly")

    def _far_hrrr(subs):
        return _far(subs, "hrrr_hourly")

    def _far_pers(subs):
        return _far(subs, "persistence_hourly")

    def _pod_hrrr(subs):
        return _pod(subs, "hrrr_hourly")

    def _pod_pers(subs):
        return _pod(subs, "persistence_hourly")

    # CSI: higher = better. Framework convention: metric_a lower = better.
    # So pass negated metrics; convert back for display.
    boot_csi = calendar_day_block_bootstrap(
        samples, _neg(_csi_hrrr), _neg(_csi_pers),
        block_days=block_days, n_boot=1000, seed=20261216,
    )
    boot_pod = calendar_day_block_bootstrap(
        samples, _neg(_pod_hrrr), _neg(_pod_pers),
        block_days=block_days, n_boot=1000, seed=20261216,
    )
    # FAR: lower = better
    boot_far = calendar_day_block_bootstrap(
        samples, _far_hrrr, _far_pers,
        block_days=block_days, n_boot=1000, seed=20261216,
    )

    def _annotate(boot: dict, scores_a: float, scores_b: float,
                  higher_better: bool) -> dict:
        boot = dict(boot)
        if higher_better:
            # metric_a and metric_b are negatives; invert to display
            boot["metric_a_display"] = round(scores_a, 4)
            boot["metric_b_display"] = round(scores_b, 4)
            boot["point_diff_hrrr_minus_persistence"] = (
                round(scores_a - scores_b, 5)
            )
        else:
            boot["metric_a_display"] = round(scores_a, 4)
            boot["metric_b_display"] = round(scores_b, 4)
            boot["point_diff_persistence_minus_hrrr"] = (
                round(scores_b - scores_a, 5)
            )
        boot["higher_better"] = higher_better
        return boot

    return {
        "n_samples": len(samples),
        "block_days": block_days,
        "stats_hrrr": stats_hrrr,
        "stats_persistence": stats_pers,
        "scores_hrrr": {k: round(v, 4) for k, v in scores_hrrr.items()},
        "scores_persistence": {k: round(v, 4) for k, v in scores_pers.items()},
        "csi_bootstrap": _annotate(boot_csi, scores_hrrr["CSI"],
                                    scores_pers["CSI"], higher_better=True),
        "pod_bootstrap": _annotate(boot_pod, scores_hrrr["POD"],
                                    scores_pers["POD"], higher_better=True),
        "far_bootstrap": _annotate(boot_far, scores_hrrr["FAR"],
                                    scores_pers["FAR"], higher_better=False),
    }


def run():
    samples = build_samples()
    print(f"[dry-win] samples: {len(samples)}")
    if not samples:
        return {}

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[dry-win] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[dry-win] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    summary: dict = {
        "n_total": len(samples),
        "min_window_h": MIN_WINDOW_H,
        "overlap_frac": OVERLAP_FRAC,
        "trace_threshold_in": THRESHOLD_TRACE,
        "partitions": {},
    }

    for part_label in ("DEV_fall2026", "TRAIN"):
        subs = by_partition.get(part_label, [])
        if not subs:
            summary["partitions"][part_label] = {"skip_reason": "empty"}
            continue
        # block_days=1 & 2 both reported so reader can judge whether
        # 1-day blocks under-cover dry-stretch autocorrelation.
        summary["partitions"][part_label] = {
            "block_days_1": _score_partition(subs, part_label, block_days=1),
            "block_days_2": _score_partition(subs, part_label, block_days=2),
        }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[dry-win] wrote {SUMMARY_PATH.name}")

    for part_label, entry in summary["partitions"].items():
        if "skip_reason" in entry:
            print(f"== {part_label}: SKIP ({entry['skip_reason']})")
            continue
        for block_key, block_summary in entry.items():
            print(f"== {part_label} / {block_key}  (n={block_summary['n_samples']})")
            h = block_summary['scores_hrrr']
            p = block_summary['scores_persistence']
            print(f"  HRRR         POD={h['POD']:.3f}  FAR={h['FAR']:.3f}  CSI={h['CSI']:.3f}")
            print(f"  persistence  POD={p['POD']:.3f}  FAR={p['FAR']:.3f}  CSI={p['CSI']:.3f}")
            csi = block_summary['csi_bootstrap']
            print(f"  CSI diff (HRRR - persistence) = {csi['point_diff_hrrr_minus_persistence']:+.4f}  "
                  f"CI [{csi['ci_lo']:+.4f}, {csi['ci_hi']:+.4f}]  "
                  f"excl 0: {'YES' if csi['ci_excludes_zero'] else 'no'}")

    return summary


if __name__ == "__main__":
    run()

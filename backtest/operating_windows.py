"""Agricultural operating-window probability forecasts.

Addresses directive #3: "Replace the broad 'any four-hour dry stretch
tomorrow' objective with specific future operating-window forecasts.
Evaluate the probability of remaining dry for the next 1, 2, 4, 6, 8
and 12 hours. Measure false assurances of dry conditions separately."

An "operating window" forecast is anchored to a specific issuance time
τ and horizon N:
  F_dry(τ, N) = forecast probability that it will remain dry from τ to
                τ + N hours, where "dry" means per-hour precip < 0.01"

Verification: compare F_dry(τ, N) to the observed indicator
  I_dry(τ, N) = 1 if ALL hourly precip in (τ, τ+N] is < 0.01, else 0

Framework-enforced via MatchedSample + require_integrity_ok +
calendar_day_block_bootstrap. Probability computed from HRRR hourly
APCP at the τ cycle; a "persistence" baseline uses the prior-day
same-hour obs indicator.

**False-assurance measurement**: when F_dry ≥ 0.9, how often does
precipitation actually occur? That's a conditional miss rate the
farmer cares about (telling them "safe to spray" when it rains is
a specific failure mode).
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
from backtest.precip_metrics import diff_cumulative
from backtest.scientific_verification import (
    MatchedSample,
    brier_at,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    source_availability_utc,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "operating_windows_summary.json"
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"

MM_TO_IN = 0.0393700787
DRY_HOURLY_THRESHOLD_IN = 0.01
OBS_STATIONS = ("CMH", "DAY", "IND", "SPI")
HORIZONS_H = (1, 2, 4, 6, 8, 12)
FALSE_ASSURANCE_CUTOFF = 0.90  # F_dry >= 0.9 → "called dry"
ET = ZoneInfo("America/New_York")


# -----------------------------------------------------------------------------
# Obs loading
# -----------------------------------------------------------------------------

def _load_iem_hourly(station: str) -> Dict[datetime, float]:
    path = IEM_HOURLY_DIR / f"{station}.jsonl"
    if not path.exists():
        return {}
    out: Dict[datetime, float] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("valid_utc")
        p = r.get("precip_in")
        if v is None or p is None:
            continue
        try:
            t = datetime.fromisoformat(v)
        except ValueError:
            continue
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        out[t] = float(p)
    return out


# -----------------------------------------------------------------------------
# HRRR hourly precip reconstruction
# -----------------------------------------------------------------------------

def _hrrr_hourly_by_station_init(archive: List[dict]
                                  ) -> Dict[Tuple[str, datetime], List[Optional[float]]]:
    """Return {(station, init_utc): [hourly precip_in; indexed by (fxx-1)]}.

    HRRR APCP_srf is cumulative-from-init-time; we diff_cumulative to
    get per-hour increments.
    """
    per_init: Dict[Tuple[str, datetime], Dict[int, float]] = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        init_iso = r.get("init_datetime")
        fxx = r.get("fxx")
        val = r.get("value")
        station = r.get("station_id")
        if None in (init_iso, fxx, val, station):
            continue
        init_utc = datetime.fromisoformat(init_iso)
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        per_init[(station, init_utc)][int(fxx)] = float(val)

    out: Dict[Tuple[str, datetime], List[Optional[float]]] = {}
    for (station, init_utc), fxx_vals in per_init.items():
        hourly_mm = diff_cumulative(fxx_vals)
        max_fxx = max(hourly_mm.keys()) if hourly_mm else 0
        series: List[Optional[float]] = [None] * max_fxx
        for fxx, mm in hourly_mm.items():
            if mm is None:
                series[fxx - 1] = None
            else:
                series[fxx - 1] = max(0.0, mm) * MM_TO_IN
        out[(station, init_utc)] = series
    return out


# -----------------------------------------------------------------------------
# Forecast P(dry for next N hours) construction
# -----------------------------------------------------------------------------

def _p_dry_from_hrrr_deterministic(hrrr_hourly_in: List[Optional[float]],
                                     N: int) -> Optional[float]:
    """Convert a deterministic HRRR hourly precipitation series to a
    deterministic indicator of dryness over the next N hours.

    Simplest honest conversion: P(dry) = 1 if HRRR forecasts every
    hour below the trace threshold; 0 otherwise. No smoothing — a
    deterministic forecast has no uncertainty structure to turn into
    a non-binary probability.

    (A calibrated version using ensemble spread is a separate module.)
    """
    if N <= 0 or len(hrrr_hourly_in) < N:
        return None
    for i in range(N):
        v = hrrr_hourly_in[i]
        if v is None:
            return None
        if v >= DRY_HOURLY_THRESHOLD_IN:
            return 0.0
    return 1.0


def _p_dry_persistence(prior_day_hourly: Optional[List[Optional[float]]],
                         issuance_hour: int, N: int) -> Optional[float]:
    """Persistence baseline: look at the same-hour slots on the prior
    day and compute the fraction that were dry.

    Returns None if prior-day coverage is incomplete for the horizon.
    """
    if prior_day_hourly is None:
        return None
    was_dry: List[bool] = []
    for i in range(N):
        slot = (issuance_hour + i) % 24
        if slot >= len(prior_day_hourly):
            return None
        v = prior_day_hourly[slot]
        if v is None:
            return None
        was_dry.append(v < DRY_HOURLY_THRESHOLD_IN)
    if not was_dry:
        return None
    return sum(1 for b in was_dry if b) / len(was_dry)


def _observed_window_dry(obs: Dict[datetime, float], issuance_utc: datetime,
                           N: int) -> Optional[bool]:
    """1 if every hour in (issuance, issuance+N] has obs < threshold; 0 else.
    None if any hour is missing from obs.
    """
    t = issuance_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = issuance_utc + timedelta(hours=N)
    hours_checked = 0
    for _ in range(N):
        v = obs.get(t)
        if v is None:
            return None
        if v >= DRY_HOURLY_THRESHOLD_IN:
            return False
        hours_checked += 1
        t += timedelta(hours=1)
        if t > end:
            break
    if hours_checked < N:
        return None
    return True


# -----------------------------------------------------------------------------
# Prior-day hourly for persistence
# -----------------------------------------------------------------------------

def _prior_day_hourly_from_obs(obs: Dict[datetime, float],
                                 anchor_utc: datetime) -> Optional[List[Optional[float]]]:
    """Return 24 hourly obs starting 24h before anchor_utc (one entry
    per hour index 0..23 where index 0 is anchor-24h, index 23 is anchor-1h).

    Returns None if ANY of those hours are missing.
    """
    out: List[Optional[float]] = []
    start = anchor_utc - timedelta(hours=24)
    for h in range(24):
        t = (start + timedelta(hours=h + 1))
        t = t.replace(minute=0, second=0, microsecond=0)
        v = obs.get(t)
        if v is None:
            return None
        out.append(v)
    return out


# -----------------------------------------------------------------------------
# Build samples
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    archive = load_archive("hrrr")
    hrrr_series = _hrrr_hourly_by_station_init(archive)

    obs_cache: Dict[str, Dict[datetime, float]] = {}
    samples: List[MatchedSample] = []
    for (station, init_utc), hourly in hrrr_series.items():
        if station not in OBS_STATIONS:
            continue
        if station not in obs_cache:
            obs_cache[station] = _load_iem_hourly(station)
        obs = obs_cache[station]

        # Issuance = publication of this HRRR cycle
        issuance_utc = source_availability_utc("hrrr", init_utc)

        # The effective "operating-window start" = issuance_utc (we
        # issue a forecast NOW, asking whether the next N hours are dry).
        # Prior-day baseline measured relative to the same issuance hour.
        prior = _prior_day_hourly_from_obs(obs, issuance_utc)

        preds_per_horizon: Dict[str, float] = {}
        obs_per_horizon: Dict[str, Optional[bool]] = {}
        for N in HORIZONS_H:
            p_hrrr = _p_dry_from_hrrr_deterministic(hourly, N)
            p_pers = _p_dry_persistence(prior, issuance_utc.hour, N)
            o = _observed_window_dry(obs, issuance_utc, N)
            preds_per_horizon[f"p_dry_hrrr_{N}h"] = (
                float(p_hrrr) if p_hrrr is not None else None)
            preds_per_horizon[f"p_dry_persistence_{N}h"] = (
                float(p_pers) if p_pers is not None else None)
            obs_per_horizon[f"dry_{N}h"] = o

        # Need at least one horizon with all three (hrrr, pers, obs) complete
        viable_horizons = [
            N for N in HORIZONS_H
            if preds_per_horizon.get(f"p_dry_hrrr_{N}h") is not None
            and preds_per_horizon.get(f"p_dry_persistence_{N}h") is not None
            and obs_per_horizon.get(f"dry_{N}h") is not None
        ]
        if not viable_horizons:
            continue

        # Build a flat predictions dict: p_dry_hrrr_<N>h, p_dry_persistence_<N>h
        preds: Dict[str, float] = {}
        for N in viable_horizons:
            preds[f"p_dry_hrrr_{N}h"] = preds_per_horizon[f"p_dry_hrrr_{N}h"]
            preds[f"p_dry_persistence_{N}h"] = preds_per_horizon[f"p_dry_persistence_{N}h"]
            # Observed indicator kept per horizon in meta (framework only
            # takes one `observed` scalar). We store dryness for the
            # LONGEST viable horizon as "observed" for ease.
        longest = max(viable_horizons)
        observed_bool = obs_per_horizon[f"dry_{longest}h"]

        target_date = issuance_utc.astimezone(ET).strftime("%Y-%m-%d")
        tag = f"{target_date}:iu{issuance_utc.strftime('%H%M')}:h{longest}"

        samples.append(MatchedSample(
            issuance_utc=issuance_utc,
            station=station,
            target_date=tag,
            valid_start_utc=issuance_utc,
            valid_end_utc=issuance_utc + timedelta(hours=longest),
            forecast_lead_h=float(longest),
            source_inits={"hrrr": init_utc},
            predictions=preds,
            observed=1.0 if observed_bool else 0.0,
            partition=partition_of_month(target_date[:7]),
            hourly_complete=True,
            meta={
                "viable_horizons":  viable_horizons,
                "obs_dry_per_horizon": {k: bool(v) for k, v in obs_per_horizon.items()
                                          if v is not None},
            },
        ))
    return samples


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

def _brier_window(variant_key: str, N: int,
                    obs_meta_key: str
                    ) -> Callable[[List[MatchedSample]], float]:
    """Return a metric fn that computes Brier for P_dry vs I_dry over subset.
    Probabilities represent P(DRY). Observation is 1=dry, 0=not dry.
    """
    def _fn(subs):
        pairs = []
        for s in subs:
            p = s.predictions.get(variant_key)
            o_bool = s.meta.get("obs_dry_per_horizon", {}).get(obs_meta_key)
            if p is None or o_bool is None:
                continue
            pairs.append((p, 1.0 if o_bool else 0.0))
        if not pairs:
            raise ValueError("no pairs")
        return mean((p - o) ** 2 for p, o in pairs)
    return _fn


def _false_assurance_rate(variant_key: str, obs_meta_key: str,
                            cutoff: float = FALSE_ASSURANCE_CUTOFF
                            ) -> Callable[[List[MatchedSample]], float]:
    """Return P(rain | P_dry >= cutoff) — the "false assurance" rate.
    Returns NaN if no samples cross the cutoff (caller handles)."""
    def _fn(subs):
        called_dry = 0
        false_assurances = 0
        for s in subs:
            p = s.predictions.get(variant_key)
            o_bool = s.meta.get("obs_dry_per_horizon", {}).get(obs_meta_key)
            if p is None or o_bool is None:
                continue
            if p >= cutoff:
                called_dry += 1
                if not o_bool:
                    false_assurances += 1
        if called_dry == 0:
            return float("nan")
        return false_assurances / called_dry
    return _fn


def _dry_climatology(obs_meta_key: str) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        obs_dry_flags = [
            s.meta.get("obs_dry_per_horizon", {}).get(obs_meta_key)
            for s in subs
        ]
        obs_dry_flags = [b for b in obs_dry_flags if b is not None]
        if not obs_dry_flags:
            return float("nan")
        return sum(1 for b in obs_dry_flags if b) / len(obs_dry_flags)
    return _fn


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run() -> dict:
    samples = build_samples()
    print(f"[op-win] samples with at least one viable horizon: {len(samples)}")
    if not samples:
        return {}
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[op-win] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[op-win] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    summary: dict = {
        "horizons_h": list(HORIZONS_H),
        "dry_hourly_threshold_in": DRY_HOURLY_THRESHOLD_IN,
        "false_assurance_cutoff":  FALSE_ASSURANCE_CUTOFF,
        "n_samples_total": len(samples),
        "stations": sorted(set(s.station for s in samples)),
        "partitions": {},
    }

    for part_label, subs in by_partition.items():
        part_entry: dict = {
            "n_samples": len(subs),
            "horizons": {},
        }
        for N in HORIZONS_H:
            hrrr_key = f"p_dry_hrrr_{N}h"
            pers_key = f"p_dry_persistence_{N}h"
            obs_key = f"dry_{N}h"
            # Only samples with this horizon viable
            viable = [s for s in subs if s.predictions.get(hrrr_key) is not None
                      and s.predictions.get(pers_key) is not None
                      and s.meta.get("obs_dry_per_horizon", {}).get(obs_key) is not None]
            if len(viable) < 5:
                part_entry["horizons"][f"{N}h"] = {
                    "skip_reason": f"only {len(viable)} viable samples"
                }
                continue
            brier_hrrr = _brier_window(hrrr_key, N, obs_key)(viable)
            brier_pers = _brier_window(pers_key, N, obs_key)(viable)
            clim = _dry_climatology(obs_key)(viable)
            fa_hrrr = _false_assurance_rate(hrrr_key, obs_key)(viable)
            fa_pers = _false_assurance_rate(pers_key, obs_key)(viable)

            boot = calendar_day_block_bootstrap(
                viable,
                _brier_window(hrrr_key, N, obs_key),
                _brier_window(pers_key, N, obs_key),
                block_days=1, n_boot=1000, seed=20261217,
            )
            abs_delta = brier_pers - brier_hrrr  # positive = HRRR better
            rel = (abs_delta / brier_pers) if brier_pers > 0 else None

            part_entry["horizons"][f"{N}h"] = {
                "n_viable":            len(viable),
                "dry_climatology":     round(clim, 4),
                "brier_hrrr":          round(brier_hrrr, 5),
                "brier_persistence":   round(brier_pers, 5),
                "absolute_delta":      round(abs_delta, 5),
                "relative_pct_improvement": (round(100 * rel, 2)
                                               if rel is not None else None),
                "ci_abs_delta_95_lo":  round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                "ci_abs_delta_95_hi":  round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                "ci_excludes_zero":    bool(boot.get("ci_excludes_zero")),
                "false_assurance_rate_hrrr":        (None if math.isnan(fa_hrrr)
                                                      else round(fa_hrrr, 4)),
                "false_assurance_rate_persistence": (None if math.isnan(fa_pers)
                                                      else round(fa_pers, 4)),
            }
        summary["partitions"][part_label] = part_entry

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[op-win] wrote {SUMMARY_PATH.name}")

    for part, entry in summary["partitions"].items():
        print(f"\n== {part} (n={entry['n_samples']})")
        print(f"{'N':>4} {'nview':>5} {'clim':>6} {'B_HRRR':>7} {'B_pers':>7} "
               f"{'Δabs':>8} {'Δrel':>7} {'CI excl':>8} {'FA_HRRR':>8} {'FA_pers':>8}")
        for h, s in entry["horizons"].items():
            if "skip_reason" in s:
                print(f"{h:>4} SKIP: {s['skip_reason']}")
                continue
            star = "YES" if s["ci_excludes_zero"] else "no"
            fa_h = s["false_assurance_rate_hrrr"]
            fa_p = s["false_assurance_rate_persistence"]
            print(f"{h:>4} {s['n_viable']:>5} {s['dry_climatology']:>6.3f} "
                   f"{s['brier_hrrr']:>7.4f} {s['brier_persistence']:>7.4f} "
                   f"{s['absolute_delta']:>+8.4f} "
                   f"{s['relative_pct_improvement'] if s['relative_pct_improvement'] is not None else '   —':>7} "
                   f"{star:>8} "
                   f"{fa_h if fa_h is not None else '    —':>8} "
                   f"{fa_p if fa_p is not None else '    —':>8}")

    return summary


if __name__ == "__main__":
    run()

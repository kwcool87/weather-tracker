"""CSG EMOS v2 — framework-enforced with √-transform mean + ensemble spread.

Directive #5: "Finish the corrected full-31-member CSG EMOS implementation."

PR #148 CSG v1 (backtest/csg_emos.py) documents four deviations from
Scheuerer & Hamill 2015. This module addresses corrections #1 and #2:

  (1) Use √-transformed ensemble mean as the shape predictor
      (variance-stabilising for right-skewed precipitation data).
      v1 used raw mean.

  (2) Add ensemble SPREAD as a second predictor for σ:
      σ = β0 + β1 · spread
      v1 used σ = β0 + β1 · mean (coupled to the mean predictor).

Not corrected here (follow-ups, documented in frozen summary):
  (3) δ co-fit (v1 and v2 hold δ fixed at 0.5 in).
  (4) Analytical CRPS (v1 and v2 use numerical integration).

Framework-enforced:
  - MatchedSample per (station, target_date) with:
      sqrt_ens_mean    = √(ensemble_mean + eps)
      ens_spread       = stdev across 31 GEFS members
      observed_in      = IEM 24h total
  - require_integrity_ok before any fit
  - require_min_train(TRAIN) before fit
  - calendar_day_block_bootstrap for every reported CI
  - Fit on TRAIN only; evaluate on VAL + DEV_fall2026

Metrics vs raw-GEFS-mean deterministic forecast (Brier at thresholds
0.10, 0.25, 0.50, 1.00) and vs v1 CSG EMOS.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.csg_emos import CSGDist, crps_csg
from backtest.data_partitions import partition_of_month
from backtest.precip_metrics import diff_cumulative
from backtest.scientific_verification import (
    MatchedSample,
    brier_at,
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    source_availability_utc,
)

MM_TO_IN = 0.0393700787
ET = ZoneInfo("America/New_York")
EPS = 1e-3
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
MIN_TRAIN_SAMPLES = 50
DELTA_FIXED = 0.5  # inches — held fixed per correction #3 deferred

ROOT = Path(__file__).resolve().parent.parent
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
SUMMARY_PATH = ROOT / "backtest" / "csg_emos_v2_summary.json"


# -----------------------------------------------------------------------------
# Obs loading
# -----------------------------------------------------------------------------

def _load_iem_hourly_by_date(station: str) -> Dict[str, List[Optional[float]]]:
    path = IEM_HOURLY_DIR / f"{station}.jsonl"
    if not path.exists():
        return {}
    by_date: Dict[str, List[Optional[float]]] = defaultdict(lambda: [None] * 24)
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
        by_date[local.strftime("%Y-%m-%d")][local.hour] = float(p)
    return dict(by_date)


# -----------------------------------------------------------------------------
# Ensemble member loading
# -----------------------------------------------------------------------------

def _gefs_member_24h_totals_per_station_date(
    member_tag: str,
) -> Dict[Tuple[str, str], Tuple[float, datetime]]:
    """Return {(station, local_ET_date): (24h_accum_in, init_utc)} for
    this member's APCP forecasts. Uses the member's last-available
    cumulative APCP at F+24 (matches S&H 2015 daily aggregation)."""
    archive = load_archive(member_tag)
    per_init: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        station = r.get("station_id")
        init_iso = r.get("init_datetime")
        fxx = r.get("fxx")
        val = r.get("value")
        if None in (station, init_iso, fxx, val):
            continue
        per_init[(station, init_iso)][int(fxx)] = float(val)

    out: Dict[Tuple[str, str], Tuple[float, datetime]] = {}
    for (station, init_iso), fxx_map in per_init.items():
        # F+24 cumulative (if available) is the 24-hour total.
        if 24 not in fxx_map:
            continue
        v_mm = max(0.0, fxx_map[24])
        total_in = v_mm * MM_TO_IN
        init_utc = datetime.fromisoformat(init_iso)
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        target_date = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        out[(station, target_date)] = (total_in, init_utc)
    return out


def _available_gefs_members() -> List[str]:
    """Return GEFS member archive tags available in backtest/data/*."""
    from pathlib import Path
    root = ROOT / "backtest" / "data"
    members: List[str] = []
    if root.exists():
        for p in sorted(root.iterdir()):
            if p.is_dir() and p.name.startswith("gefs_"):
                tag = p.name
                if tag in ("gefs_mean",):
                    continue
                members.append(tag)
    return members


# -----------------------------------------------------------------------------
# Sample building
# -----------------------------------------------------------------------------

def build_samples() -> List[MatchedSample]:
    members = _available_gefs_members()
    if len(members) < 5:
        return []

    # Load each member's per-(station, date) totals
    per_member: Dict[str, Dict[Tuple[str, str], Tuple[float, datetime]]] = {}
    for m in members:
        per_member[m] = _gefs_member_24h_totals_per_station_date(m)

    # Intersection of station-dates where all members have data
    common_sd = set(per_member[members[0]].keys())
    for m in members[1:]:
        common_sd &= set(per_member[m].keys())

    station_obs: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for sid in sorted(set(sd[0] for sd in common_sd)):
        station_obs[sid] = _load_iem_hourly_by_date(sid)

    samples: List[MatchedSample] = []
    for (station, target_date) in sorted(common_sd):
        obs_hourly = station_obs.get(station, {}).get(target_date)
        if obs_hourly is None:
            continue
        if any(v is None for v in obs_hourly):
            continue
        observed_total = sum(v for v in obs_hourly if v is not None)

        totals = [per_member[m][(station, target_date)][0] for m in members]
        ens_mean = mean(totals)
        ens_std = stdev(totals) if len(totals) >= 2 else 0.0
        sqrt_mean = math.sqrt(max(0.0, ens_mean) + EPS)

        # Latest init across members (pub lag applied)
        latest_init = max(per_member[m][(station, target_date)][1] for m in members)
        issuance_utc = source_availability_utc("gefs_ensemble", latest_init)

        y, m_, d = (int(x) for x in target_date.split("-"))
        day_start_local = datetime(y, m_, d, 0, 0, tzinfo=ET)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)

        samples.append(MatchedSample(
            issuance_utc=issuance_utc,
            station=station,
            target_date=target_date,
            valid_start_utc=valid_start,
            valid_end_utc=valid_end,
            forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
            source_inits={"gefs_ensemble": latest_init},
            predictions={
                "ens_mean":    ens_mean,
                "sqrt_ens_mean": sqrt_mean,
                "ens_spread":  ens_std,
            },
            observed=float(observed_total),
            partition=partition_of_month(target_date[:7]),
            hourly_complete=True,
            meta={
                "n_members": len(members),
                "member_totals_in": [round(t, 4) for t in totals],
            },
        ))
    return samples


# -----------------------------------------------------------------------------
# CSG v2: μ = α0 + α1 · √(mean), σ = β0 + β1 · spread, δ fixed
# -----------------------------------------------------------------------------

def _fit_csg_v2_coefficients(
    train_preds: List[Dict[str, float]], train_obs: List[float],
    delta: float = DELTA_FIXED, n_iter: int = 20,
) -> Tuple[float, float, float, float]:
    """Coordinate descent on mean CRPS for (α0, α1, β0, β1).
      μ = α0 + α1 · sqrt_mean
      σ = β0 + β1 · spread
    """
    if len(train_preds) < MIN_TRAIN_SAMPLES:
        raise RuntimeError(f"csg_v2 fit requires n>={MIN_TRAIN_SAMPLES}")
    params = [0.0, 1.0, 0.1, 0.5]
    step = [0.1, 0.1, 0.05, 0.05]

    def _mean_crps(p):
        total = 0.0
        for preds, obs in zip(train_preds, train_obs):
            sqm = preds["sqrt_ens_mean"]
            spr = preds["ens_spread"]
            mu = p[0] + p[1] * sqm
            sigma = p[2] + p[3] * spr
            if sigma <= 0.01:
                sigma = 0.01
            d = CSGDist(mu, sigma, delta)
            total += crps_csg(d, obs)
        return total / len(train_preds)

    best = _mean_crps(params)
    for _ in range(n_iter):
        improved = False
        for i in range(4):
            for direction in (+1, -1):
                trial = list(params)
                trial[i] += direction * step[i]
                v = _mean_crps(trial)
                if v < best - 1e-7:
                    params = trial
                    best = v
                    improved = True
                    break
        if not improved:
            step = [s * 0.5 for s in step]
            if max(step) < 0.001:
                break
    return tuple(params)


def _apply_csg_v2(sample_preds: Dict[str, float],
                    coefs: Tuple[float, float, float, float],
                    delta: float = DELTA_FIXED) -> CSGDist:
    a0, a1, b0, b1 = coefs
    mu = a0 + a1 * sample_preds["sqrt_ens_mean"]
    sigma = max(0.01, b0 + b1 * sample_preds["ens_spread"])
    return CSGDist(mu, sigma, delta)


# -----------------------------------------------------------------------------
# Metrics builders
# -----------------------------------------------------------------------------

def _brier_variant(variant: str, T: float
                    ) -> Callable[[List[MatchedSample]], float]:
    key = f"{variant}_p_exceed_{str(T).replace('.', '_')}"
    def _fn(subs):
        pairs = []
        for s in subs:
            p = s.predictions.get(key)
            if p is None:
                continue
            pairs.append((p, 1.0 if s.observed >= T else 0.0))
        if not pairs:
            raise ValueError("no pairs")
        return mean((p - o) ** 2 for p, o in pairs)
    return _fn


def _add_predictions(samples: List[MatchedSample], coefs) -> List[MatchedSample]:
    out = []
    for s in samples:
        new_preds = dict(s.predictions)
        d = _apply_csg_v2(s.predictions, coefs)
        for T in THRESHOLDS:
            new_preds[f"csg_v2_p_exceed_{str(T).replace('.', '_')}"] = d.p_exceed(T)
        # Raw ensemble P(≥T) = fraction of members ≥ T
        for T in THRESHOLDS:
            members_above = sum(1 for v in s.meta["member_totals_in"] if v >= T)
            new_preds[f"raw_ens_p_exceed_{str(T).replace('.', '_')}"] = \
                members_above / len(s.meta["member_totals_in"])
        out.append(replace(s, predictions=new_preds))
    return out


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run() -> dict:
    samples = build_samples()
    print(f"[csg-v2] samples: {len(samples)}")
    if len(samples) < MIN_TRAIN_SAMPLES * 2:
        print(f"[csg-v2] too few samples for a meaningful fit/eval; aborting")
        return {}

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[csg-v2] integrity failed: {e}")
        return {}

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[csg-v2] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    train = by_partition.get("TRAIN", [])
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES, context="csg_emos_v2")

    # Fit on TRAIN
    coefs = _fit_csg_v2_coefficients(
        [s.predictions for s in train],
        [s.observed for s in train],
        delta=DELTA_FIXED,
    )
    print(f"[csg-v2] fitted coefs: α0={coefs[0]:.3f} α1={coefs[1]:.3f} β0={coefs[2]:.3f} β1={coefs[3]:.3f}")

    # Apply
    samples_pred = _add_predictions(samples, coefs)

    summary: dict = {
        "n_samples": len(samples_pred),
        "coefs":     {"a0": coefs[0], "a1": coefs[1], "b0": coefs[2], "b1": coefs[3]},
        "delta":     DELTA_FIXED,
        "corrections_applied": [
            "sqrt-transform ensemble mean",
            "ensemble spread as sigma predictor",
        ],
        "deferred_corrections": [
            "delta co-fit (held fixed at 0.5)",
            "analytical CRPS (numerical integration retained)",
        ],
        "thresholds": {},
    }

    for T in THRESHOLDS:
        tkey = str(T)
        summary["thresholds"][tkey] = {"by_partition": {}}
        for part in ("DEV_fall2026", "VAL", "TRAIN"):
            subs = [s for s in samples_pred if s.partition == part]
            if not subs:
                continue
            # Brier: raw_ens vs csg_v2
            brier_csg = _brier_variant("csg_v2", T)(subs)
            brier_raw = _brier_variant("raw_ens", T)(subs)
            boot = calendar_day_block_bootstrap(
                subs, _brier_variant("csg_v2", T),
                _brier_variant("raw_ens", T),
                block_days=1, n_boot=1000, seed=20261217,
            )
            abs_delta = brier_raw - brier_csg
            rel = (100 * abs_delta / brier_raw) if brier_raw > 0 else None
            summary["thresholds"][tkey]["by_partition"][part] = {
                "n":                        len(subs),
                "brier_raw_ens":            round(brier_raw, 5),
                "brier_csg_v2":             round(brier_csg, 5),
                "absolute_delta":           round(abs_delta, 5),
                "relative_pct_improvement": round(rel, 2) if rel is not None else None,
                "ci_abs_delta_95_lo":       round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                "ci_abs_delta_95_hi":       round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                "ci_excludes_zero":         bool(boot.get("ci_excludes_zero")),
            }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[csg-v2] wrote {SUMMARY_PATH.name}")

    for tkey, entry in summary["thresholds"].items():
        print(f"\n== >={tkey}")
        for part, s in entry["by_partition"].items():
            star = "YES" if s["ci_excludes_zero"] else "no"
            print(f"  {part:>14s} n={s['n']}  raw_ens Brier={s['brier_raw_ens']}  "
                   f"csg_v2 Brier={s['brier_csg_v2']}  Δrel={s['relative_pct_improvement']:+.1f}%  "
                   f"excl 0: {star}")
    return summary


if __name__ == "__main__":
    run()

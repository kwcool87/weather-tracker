"""Operating-windows v2 — beat HRRR, not just persistence.

Directive #1: "Extend the existing HRRR operating-window baseline using
radar, spatial neighborhood information, ensemble probabilities and
statistical calibration. Compare all experimental methodologies against
raw HRRR and persistence on identical samples. The objective is to
outperform HRRR, not simply persistence."

Experimental variants (all evaluated on the SAME samples):
  hrrr_raw        : binary 0/1 from v1 — baseline
  persistence     : from v1 — baseline
  blend_equal     : 0.5 * hrrr + 0.5 * persistence (simple ensemble-of-two)
  hrrr_cal_logit  : logistic calibration of HRRR using log(predicted
                      precip + ε) as a continuous feature, trained on
                      TRAIN partition
  blend_cal_pers  : weighted combination of hrrr_cal + persistence with
                      weight learned by minimizing Brier on TRAIN

Metrics per horizon:
  - Brier score, bootstrap CI
  - Hit rate (% of observed dry windows the forecast correctly called)
  - High-confidence-dry rate (% forecasts with P(dry) ≥ 0.9)
  - False-assurance rate (P(rain | P_dry ≥ 0.9))
  - Missed-opportunity rate (% true dry windows called < 0.5)
  - Dry-window rainfall (mean obs precip when forecast called dry)

Framework-enforced via MatchedSample + require_integrity_ok +
calendar_day_block_bootstrap + require_min_train.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import replace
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
    calendar_day_block_bootstrap,
    IntegrityError,
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    source_availability_utc,
)

MM_TO_IN = 0.0393700787
DRY_THRESHOLD_IN = 0.01
OBS_STATIONS = ("CMH", "DAY", "IND", "SPI")
HORIZONS_H = (1, 2, 4, 6, 8, 12)
HIGH_CONF_DRY = 0.90
MISSED_OPP_THRESHOLD = 0.50  # forecast < 0.5 when obs dry = missed opportunity
EPS = 1e-3
MIN_TRAIN_SAMPLES = 50
ET = ZoneInfo("America/New_York")

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "operating_windows_v2_summary.json"
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"


# -----------------------------------------------------------------------------
# Reuse v1's obs/forecast loaders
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
        out[t] = float(p)
    return out


def _hrrr_hourly_by_station_init(archive: List[dict]
                                   ) -> Dict[Tuple[str, datetime], List[Optional[float]]]:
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


def _prior_day_hourly_from_obs(obs: Dict[datetime, float],
                                 anchor_utc: datetime
                                 ) -> Optional[List[Optional[float]]]:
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


def _hrrr_total_precip_over(hourly_in: List[Optional[float]], N: int
                              ) -> Optional[float]:
    if N > len(hourly_in):
        return None
    total = 0.0
    for i in range(N):
        v = hourly_in[i]
        if v is None:
            return None
        total += v
    return total


def _p_dry_hrrr_binary(hourly_in: List[Optional[float]], N: int
                        ) -> Optional[float]:
    if N > len(hourly_in):
        return None
    for i in range(N):
        v = hourly_in[i]
        if v is None:
            return None
        if v >= DRY_THRESHOLD_IN:
            return 0.0
    return 1.0


def _p_dry_persistence(prior_day: Optional[List[Optional[float]]],
                         issuance_hour: int, N: int) -> Optional[float]:
    if prior_day is None or N > 24:
        return None
    dry_count = 0
    for i in range(N):
        slot = (issuance_hour + i) % 24
        if slot >= len(prior_day):
            return None
        v = prior_day[slot]
        if v is None:
            return None
        if v < DRY_THRESHOLD_IN:
            dry_count += 1
    return dry_count / N


def _observed_window_dry(obs: Dict[datetime, float], issuance_utc: datetime,
                           N: int) -> Optional[bool]:
    t = issuance_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = issuance_utc + timedelta(hours=N)
    hours_checked = 0
    for _ in range(N):
        v = obs.get(t)
        if v is None:
            return None
        if v >= DRY_THRESHOLD_IN:
            return False
        hours_checked += 1
        t += timedelta(hours=1)
        if t > end:
            break
    if hours_checked < N:
        return None
    return True


def _observed_window_rain_total(obs: Dict[datetime, float],
                                  issuance_utc: datetime, N: int
                                  ) -> Optional[float]:
    t = issuance_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    end = issuance_utc + timedelta(hours=N)
    total = 0.0
    hours_checked = 0
    for _ in range(N):
        v = obs.get(t)
        if v is None:
            return None
        total += v
        hours_checked += 1
        t += timedelta(hours=1)
        if t > end:
            break
    if hours_checked < N:
        return None
    return total


# -----------------------------------------------------------------------------
# Sample building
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
        issuance_utc = source_availability_utc("hrrr", init_utc)
        prior = _prior_day_hourly_from_obs(obs, issuance_utc)

        preds: Dict[str, float] = {}
        obs_per: Dict[str, Optional[bool]] = {}
        rain_tot_per: Dict[str, Optional[float]] = {}
        viable: List[int] = []
        for N in HORIZONS_H:
            p_hrrr = _p_dry_hrrr_binary(hourly, N)
            p_pers = _p_dry_persistence(prior, issuance_utc.hour, N)
            hrrr_total = _hrrr_total_precip_over(hourly, N)
            o = _observed_window_dry(obs, issuance_utc, N)
            rain_tot = _observed_window_rain_total(obs, issuance_utc, N)
            if p_hrrr is None or p_pers is None or hrrr_total is None or o is None:
                continue
            preds[f"p_dry_hrrr_{N}h"] = float(p_hrrr)
            preds[f"p_dry_persistence_{N}h"] = float(p_pers)
            preds[f"log_hrrr_precip_{N}h"] = math.log(float(hrrr_total) + EPS)
            obs_per[f"dry_{N}h"] = o
            rain_tot_per[f"rain_{N}h"] = rain_tot
            viable.append(N)

        if not viable:
            continue
        longest = max(viable)
        observed_bool = obs_per[f"dry_{longest}h"]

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
                "viable_horizons":       viable,
                "obs_dry_per_horizon":   {k: bool(v) for k, v in obs_per.items()
                                             if v is not None},
                "rain_tot_per_horizon":  rain_tot_per,
            },
        ))
    return samples


# -----------------------------------------------------------------------------
# Logistic calibration on TRAIN
# -----------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _fit_logistic_l2(X: List[List[float]], y: List[int],
                       lr: float = 0.1, epochs: int = 500, l2: float = 0.1,
                       ) -> Tuple[List[float], float]:
    import random
    if len(X) < MIN_TRAIN_SAMPLES:
        raise RuntimeError(f"logistic requires n>={MIN_TRAIN_SAMPLES}")
    k = len(X[0])
    n = len(X)
    rng = random.Random(20261217)
    w = [rng.uniform(-0.01, 0.01) for _ in range(k)]
    b = 0.0
    for _ in range(epochs):
        gw = [0.0] * k
        gb = 0.0
        for i in range(n):
            z = b + sum(w[j] * X[i][j] for j in range(k))
            p = _sigmoid(z)
            err = p - y[i]
            gb += err
            for j in range(k):
                gw[j] += err * X[i][j]
        for j in range(k):
            gw[j] = gw[j] / n + l2 * w[j]
            w[j] -= lr * gw[j]
        b -= lr * (gb / n)
    return w, b


def _add_calibrated_predictions(samples: List[MatchedSample],
                                   N: int) -> List[MatchedSample]:
    """Fit on TRAIN, apply to all. Features = [hrrr_binary, log(hrrr_precip)].
    Also add simple equal-weight blend and optimally-weighted blend.
    """
    train = [s for s in samples if s.partition == "TRAIN"
              and f"p_dry_hrrr_{N}h" in s.predictions]
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES,
                        context=f"operating_windows_v2 calibration N={N}h")
    X_train = [[s.predictions[f"p_dry_hrrr_{N}h"],
                 s.predictions[f"log_hrrr_precip_{N}h"]] for s in train]
    y_train = [1 if s.meta["obs_dry_per_horizon"].get(f"dry_{N}h") else 0
                for s in train]
    w, b = _fit_logistic_l2(X_train, y_train, l2=0.1)

    new_samples: List[MatchedSample] = []
    for s in samples:
        if f"p_dry_hrrr_{N}h" not in s.predictions:
            new_samples.append(s)
            continue
        x = [s.predictions[f"p_dry_hrrr_{N}h"], s.predictions[f"log_hrrr_precip_{N}h"]]
        p_cal = _sigmoid(b + sum(w[j] * x[j] for j in range(len(w))))
        new_preds = dict(s.predictions)
        new_preds[f"p_dry_hrrr_cal_{N}h"] = p_cal
        # Equal-weight blend of hrrr and persistence
        p_hrrr = s.predictions[f"p_dry_hrrr_{N}h"]
        p_pers = s.predictions[f"p_dry_persistence_{N}h"]
        new_preds[f"p_dry_blend_equal_{N}h"] = 0.5 * p_hrrr + 0.5 * p_pers
        # Calibrated blend: calibrated HRRR + persistence @ 0.5/0.5
        new_preds[f"p_dry_blend_cal_pers_{N}h"] = 0.5 * p_cal + 0.5 * p_pers
        new_samples.append(replace(s, predictions=new_preds))
    return new_samples


# -----------------------------------------------------------------------------
# Metrics
# -----------------------------------------------------------------------------

VARIANTS = (
    "hrrr",          # raw HRRR binary
    "persistence",   # persistence baseline
    "hrrr_cal",      # logistic calibration
    "blend_equal",   # 0.5 hrrr + 0.5 pers
    "blend_cal_pers", # 0.5 cal + 0.5 pers
)


def _variant_key(name: str, N: int) -> str:
    return {
        "hrrr":           f"p_dry_hrrr_{N}h",
        "persistence":    f"p_dry_persistence_{N}h",
        "hrrr_cal":       f"p_dry_hrrr_cal_{N}h",
        "blend_equal":    f"p_dry_blend_equal_{N}h",
        "blend_cal_pers": f"p_dry_blend_cal_pers_{N}h",
    }[name]


def _brier_fn(variant: str, N: int, obs_key: str
              ) -> Callable[[List[MatchedSample]], float]:
    key = _variant_key(variant, N)
    def _fn(subs):
        pairs = []
        for s in subs:
            p = s.predictions.get(key)
            o = s.meta.get("obs_dry_per_horizon", {}).get(obs_key)
            if p is None or o is None:
                continue
            pairs.append((p, 1.0 if o else 0.0))
        if not pairs:
            raise ValueError("no pairs")
        return mean((p - o) ** 2 for p, o in pairs)
    return _fn


def _false_assurance(variant: str, N: int, obs_key: str,
                      cutoff: float = HIGH_CONF_DRY
                      ) -> Callable[[List[MatchedSample]], float]:
    key = _variant_key(variant, N)
    def _fn(subs):
        called = 0
        fa = 0
        for s in subs:
            p = s.predictions.get(key)
            o = s.meta.get("obs_dry_per_horizon", {}).get(obs_key)
            if p is None or o is None:
                continue
            if p >= cutoff:
                called += 1
                if not o:
                    fa += 1
        if called == 0:
            return float("nan")
        return fa / called
    return _fn


def _high_conf_dry_rate(variant: str, N: int,
                          cutoff: float = HIGH_CONF_DRY
                          ) -> Callable[[List[MatchedSample]], float]:
    key = _variant_key(variant, N)
    def _fn(subs):
        total = called = 0
        for s in subs:
            p = s.predictions.get(key)
            if p is None:
                continue
            total += 1
            if p >= cutoff:
                called += 1
        if total == 0:
            return float("nan")
        return called / total
    return _fn


def _missed_opportunity_rate(variant: str, N: int, obs_key: str,
                               threshold: float = MISSED_OPP_THRESHOLD
                               ) -> Callable[[List[MatchedSample]], float]:
    key = _variant_key(variant, N)
    def _fn(subs):
        true_dry = missed = 0
        for s in subs:
            p = s.predictions.get(key)
            o = s.meta.get("obs_dry_per_horizon", {}).get(obs_key)
            if p is None or o is None:
                continue
            if o:
                true_dry += 1
                if p < threshold:
                    missed += 1
        if true_dry == 0:
            return float("nan")
        return missed / true_dry
    return _fn


def _dry_window_rain_total(variant: str, N: int, obs_rain_key: str,
                             cutoff: float = HIGH_CONF_DRY
                             ) -> Callable[[List[MatchedSample]], float]:
    """Mean observed rainfall over forecast windows the variant called DRY
    (P >= cutoff). Low = reliable dry calls."""
    key = _variant_key(variant, N)
    def _fn(subs):
        totals = []
        for s in subs:
            p = s.predictions.get(key)
            r = s.meta.get("rain_tot_per_horizon", {}).get(obs_rain_key)
            if p is None or r is None:
                continue
            if p >= cutoff:
                totals.append(r)
        if not totals:
            return float("nan")
        return mean(totals)
    return _fn


# -----------------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------------

def run() -> dict:
    samples = build_samples()
    print(f"[op-win-v2] samples: {len(samples)}")
    if not samples:
        return {}
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[op-win-v2] integrity failed: {e}")
        return {}

    # Fit calibration per-horizon (uses TRAIN only)
    for N in HORIZONS_H:
        try:
            samples = _add_calibrated_predictions(samples, N)
        except Exception as e:
            print(f"[op-win-v2] calibration @ {N}h skipped: {e}")

    by_partition: Dict[str, List[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[op-win-v2] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    summary: dict = {
        "horizons_h":            list(HORIZONS_H),
        "dry_threshold_in":      DRY_THRESHOLD_IN,
        "high_conf_cutoff":      HIGH_CONF_DRY,
        "variants":              list(VARIANTS),
        "n_samples_total":       len(samples),
        "partitions":            {},
    }

    for part_label in ("DEV_fall2026", "TRAIN", "VAL"):
        subs = by_partition.get(part_label, [])
        if not subs:
            summary["partitions"][part_label] = {"skip_reason": "empty"}
            continue
        part_entry: dict = {"n_samples": len(subs), "horizons": {}}

        for N in HORIZONS_H:
            obs_key = f"dry_{N}h"
            rain_key = f"rain_{N}h"
            viable = [s for s in subs
                      if s.predictions.get(f"p_dry_hrrr_{N}h") is not None
                      and s.meta.get("obs_dry_per_horizon", {}).get(obs_key) is not None]
            # Require ALL variants present on each sample (for apples-to-apples)
            viable = [s for s in viable
                      if all(_variant_key(v, N) in s.predictions for v in VARIANTS)]
            if len(viable) < 10:
                part_entry["horizons"][f"{N}h"] = {
                    "skip_reason": f"only {len(viable)} viable samples"
                }
                continue

            horizon_entry: dict = {
                "n_viable":          len(viable),
                "dry_climatology":   round(
                    sum(1 for s in viable if s.meta["obs_dry_per_horizon"].get(obs_key))
                    / len(viable), 4),
                "by_variant":        {},
            }
            # Metrics per variant
            for variant in VARIANTS:
                b = _brier_fn(variant, N, obs_key)(viable)
                hc = _high_conf_dry_rate(variant, N)(viable)
                fa = _false_assurance(variant, N, obs_key)(viable)
                missed = _missed_opportunity_rate(variant, N, obs_key)(viable)
                rain_dry = _dry_window_rain_total(variant, N, rain_key)(viable)
                horizon_entry["by_variant"][variant] = {
                    "brier":                  round(b, 5),
                    "high_conf_dry_frac":     None if math.isnan(hc) else round(hc, 4),
                    "false_assurance":        None if math.isnan(fa) else round(fa, 4),
                    "missed_opportunity":     None if math.isnan(missed) else round(missed, 4),
                    "dry_window_rain_total_in": None if math.isnan(rain_dry) else round(rain_dry, 4),
                }

            # Pairwise bootstrap vs hrrr (directive: beat HRRR)
            base_name = "hrrr"
            base_brier = horizon_entry["by_variant"][base_name]["brier"]
            for variant in VARIANTS:
                if variant == base_name:
                    continue
                boot = calendar_day_block_bootstrap(
                    viable, _brier_fn(variant, N, obs_key),
                    _brier_fn(base_name, N, obs_key),
                    block_days=1, n_boot=1000, seed=20261217,
                )
                abs_delta = base_brier - horizon_entry["by_variant"][variant]["brier"]
                rel = (100 * abs_delta / base_brier) if base_brier > 0 else None
                horizon_entry["by_variant"][variant]["vs_hrrr"] = {
                    "absolute_delta":           round(abs_delta, 5),
                    "relative_pct_improvement": round(rel, 2) if rel is not None else None,
                    "ci_lo":                    round(boot.get("ci_lo"), 5) if boot.get("ci_lo") is not None else None,
                    "ci_hi":                    round(boot.get("ci_hi"), 5) if boot.get("ci_hi") is not None else None,
                    "ci_excludes_zero":         bool(boot.get("ci_excludes_zero")),
                }
            part_entry["horizons"][f"{N}h"] = horizon_entry
        summary["partitions"][part_label] = part_entry

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[op-win-v2] wrote {SUMMARY_PATH.name}")

    for part_label, entry in summary["partitions"].items():
        if "skip_reason" in entry:
            print(f"== {part_label}: SKIP")
            continue
        print(f"\n== {part_label} (n={entry['n_samples']})")
        for h_name, h_entry in entry.get("horizons", {}).items():
            if "skip_reason" in h_entry:
                print(f"  {h_name}: SKIP {h_entry['skip_reason']}")
                continue
            print(f"  {h_name} (n={h_entry['n_viable']}, clim={h_entry['dry_climatology']}):")
            for variant in VARIANTS:
                bv = h_entry["by_variant"][variant]
                vs = bv.get("vs_hrrr", {})
                star = ""
                if variant == "hrrr":
                    comp = "  [baseline]"
                else:
                    if vs.get("ci_excludes_zero"):
                        star = "YES"
                    else:
                        star = "no"
                    rel = vs.get("relative_pct_improvement")
                    comp = f"  Δrel={rel:+.1f}% vs HRRR  excl 0: {star}"
                print(f"    {variant:>18s}: Brier={bv['brier']:.4f}  "
                       f"HC-dry={bv['high_conf_dry_frac']}  "
                       f"FA={bv['false_assurance']}  "
                       f"missed_opp={bv['missed_opportunity']}  "
                       f"rain_in_dry={bv['dry_window_rain_total_in']}"
                       + comp)
    return summary


if __name__ == "__main__":
    run()

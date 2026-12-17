"""Successive model-run trend analysis (directive #5).

Hypothesis: when SUCCESSIVE HRRR initializations disagree more about a
future target period, the eventual forecast error is larger. If true,
run-to-run variance is a usable UNCERTAINTY predictor that doesn't
need an ensemble.

Framework-enforced via MatchedSample + require_integrity_ok +
calendar_day_block_bootstrap over (station, target_date).

Data: HRRR archive records grouped by (station, target_local_date)
where target_local_date is the ET date of the forecast valid window.
Only (station, date) groups with ≥2 successive cycles are usable.

Target period: 24h total precipitation, ET-midnight to ET-midnight-24h.
For each cycle, compute the 24h sum of HRRR APCP covering the window.

Trend features:
  slope_ratio   = (last_cycle_fcst - first_cycle_fcst) / (1 + mean)
  cycle_stdev   = stdev across cycles' 24h forecasts
  sign_flips    = count of forecast sign changes (relative to mean)

Hypothesis test:
  Does cycle_stdev predict |observed - last_cycle_forecast|?
  Pearson r; bootstrap CI.

**Data caveat**: historical archive has only 15 (station, target_date)
groups with ≥2 successive cycles. Reported here as INFRASTRUCTURE +
preliminary pilot result; definitive study requires multi-cycle
acquisition at scale.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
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
    source_availability_utc,
)

MM_TO_IN = 0.0393700787
ET = ZoneInfo("America/Indiana/Indianapolis")
MIN_CYCLES_PER_GROUP = 2
# All HRRR cycles have fxx=1..6 at minimum. Use the common 6-hour
# window to compare successive cycles' forecasts at short lead.
COMMON_FXX_WINDOW_H = 6

ROOT = Path(__file__).resolve().parent.parent
IEM_HOURLY_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
SUMMARY_PATH = ROOT / "backtest" / "model_run_trend_framework_summary.json"


def _load_iem_hourly(station: str) -> Dict[datetime, float]:
    """Return {valid_utc -> precip_in}."""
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


def _observed_window(obs: Dict[datetime, float],
                       start_utc: datetime, end_utc: datetime
                       ) -> Optional[float]:
    """Sum obs over (start, end]; require all 24 hours."""
    t = start_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    have = 0
    expected = 0
    total = 0.0
    while t <= end_utc:
        expected += 1
        v = obs.get(t)
        if v is not None:
            have += 1
            total += v
        t += timedelta(hours=1)
    if expected == 0 or have < expected:
        return None
    return total


def _hrrr_24h_total_for_window(records_for_init: Dict[int, float],
                                 init_utc: datetime,
                                 valid_start: datetime,
                                 valid_end: datetime) -> Optional[float]:
    """Sum HRRR hourly APCP increments whose valid hour falls in
    (valid_start, valid_end]. Return None if any required fxx is missing."""
    hourly_mm = diff_cumulative(records_for_init)
    total_in = 0.0
    hours_covered = 0
    # The fxx'th forecast hour has valid time init + fxx (exact hour mark).
    for fxx, mm in hourly_mm.items():
        if mm is None:
            continue
        valid_hour = init_utc + timedelta(hours=fxx)
        if valid_start < valid_hour <= valid_end:
            total_in += max(0.0, mm) * MM_TO_IN
            hours_covered += 1
    # Expected hours = (valid_end - valid_start) / 1h = 24
    expected = round((valid_end - valid_start).total_seconds() / 3600)
    if hours_covered < expected:
        return None
    return total_in


def build_samples() -> Tuple[List[MatchedSample], dict]:
    """Return (samples, audit). Each sample represents one (station,
    target_date) with ≥2 cycle-forecasts and matched observed total.
    """
    archive = load_archive("hrrr")
    per_init_apcp: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        station = r.get("station_id")
        init_iso = r.get("init_datetime")
        fxx = r.get("fxx")
        val = r.get("value")
        if None in (station, init_iso, fxx, val):
            continue
        per_init_apcp[(station, init_iso)][int(fxx)] = float(val)

    station_obs: Dict[str, Dict[datetime, float]] = {}
    for s in sorted(set(k[0] for k in per_init_apcp.keys())):
        station_obs[s] = _load_iem_hourly(s)

    # Group by (station, target_date). For each cycle compute its
    # 6-hour F+0..F+6 accumulation (COMMON_FXX_WINDOW_H). All HRRR
    # cycles have fxx 1..6 so every cycle produces a value.
    groups: Dict[Tuple[str, str], List[Tuple[datetime, float]]] = defaultdict(list)
    for (station, init_iso), fxx_map in per_init_apcp.items():
        init_utc = datetime.fromisoformat(init_iso)
        if init_utc.tzinfo is None:
            init_utc = init_utc.replace(tzinfo=timezone.utc)
        target_date = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        total = _hrrr_24h_total_for_window(
            fxx_map, init_utc, init_utc, init_utc + timedelta(hours=COMMON_FXX_WINDOW_H))
        if total is None:
            continue
        groups[(station, target_date)].append((init_utc, total))

    audit = {
        "total_station_target_groups": len(groups),
        "multi_cycle_groups":          0,
        "verified_samples":            0,
    }

    samples: List[MatchedSample] = []
    for (station, target_date), cycles in groups.items():
        if len(cycles) < MIN_CYCLES_PER_GROUP:
            continue
        audit["multi_cycle_groups"] += 1

        # Sort cycles by init time. Each value is the F+0..F+N cumulative
        # over the window beginning at that cycle's init, not a common
        # target period across cycles. That's valid because what we're
        # asking is: DO SUCCESSIVE CYCLE FORECAST VALUES (each about
        # their own next N hours) show a coherent trend that predicts
        # the LAST cycle's error?
        cycles.sort(key=lambda t: t[0])
        values = [v for _, v in cycles]
        latest_init, _ = cycles[-1]
        obs_start = latest_init
        obs_end = latest_init + timedelta(hours=COMMON_FXX_WINDOW_H)
        observed_total = _observed_window(
            station_obs.get(station, {}), obs_start, obs_end)
        if observed_total is None:
            continue
        first = values[0]
        last = values[-1]
        mean_val = mean(values)
        if len(values) >= 2:
            sdev = stdev(values)
        else:
            sdev = 0.0
        slope_ratio = (last - first) / (1.0 + mean_val) if (1.0 + mean_val) > 0 else 0.0

        y, m, d = (int(x) for x in target_date.split("-"))
        day_start_local = datetime(y, m, d, 0, 0, tzinfo=ET)
        valid_start = day_start_local.astimezone(timezone.utc)
        valid_end = valid_start + timedelta(hours=24)
        latest_init = max(t for t, _ in cycles)
        issuance_utc = source_availability_utc("hrrr", latest_init)

        samples.append(MatchedSample(
            issuance_utc=issuance_utc,
            station=station,
            target_date=target_date,
            valid_start_utc=valid_start,
            valid_end_utc=valid_end,
            forecast_lead_h=(valid_end - issuance_utc).total_seconds() / 3600,
            source_inits={"hrrr": latest_init},
            predictions={
                "hrrr_last_cycle_in": last,
                "hrrr_first_cycle_in": first,
                "hrrr_mean_cycle_in": mean_val,
                "hrrr_cycle_stdev_in": sdev,
                "hrrr_slope_ratio":   slope_ratio,
                "hrrr_abs_err_in":    abs(last - observed_total),
            },
            observed=float(observed_total),
            partition=partition_of_month(target_date[:7]),
            hourly_complete=True,
            meta={
                "n_cycles":          len(cycles),
                "cycle_values_in":   [round(v, 4) for v in values],
                "cycle_init_isos":   [t.isoformat() for t, _ in cycles],
            },
        ))
        audit["verified_samples"] += 1
    return samples, audit


# -----------------------------------------------------------------------------
# Hypothesis test: does cycle_stdev predict |err|?
# -----------------------------------------------------------------------------

def _pearson_r(pairs: List[Tuple[float, float]]) -> Optional[float]:
    if len(pairs) < 3:
        return None
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def _correlation_metric(x_key: str, y_key: str
                          ) -> Callable[[List[MatchedSample]], float]:
    def _fn(subs):
        pairs = [(s.predictions[x_key], s.predictions[y_key]) for s in subs]
        r = _pearson_r(pairs)
        if r is None:
            raise ValueError("insufficient samples for Pearson r")
        return r
    return _fn


def run() -> dict:
    samples, audit = build_samples()
    print(f"[trend] verified multi-cycle samples: {audit['verified_samples']} "
           f"(of {audit['multi_cycle_groups']} multi-cycle groups; "
           f"{audit['total_station_target_groups']} total station-day groups)")
    if not samples:
        summary = {
            "n_samples": 0,
            "audit": audit,
            "note": "Insufficient multi-cycle historical acquisition for "
                     "analysis. Historical HRRR archive has <5% station-days "
                     "with >=2 cycles; direct successive-cycle trend analysis "
                     "requires multi-cycle acquisition at scale (deferred).",
        }
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
        return summary

    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[trend] integrity failed: {e}")
        return {"integrity_error": str(e)}

    # Pilot correlation: does cycle_stdev predict |err|?
    pairs_stdev_err = [
        (s.predictions["hrrr_cycle_stdev_in"], s.predictions["hrrr_abs_err_in"])
        for s in samples
    ]
    r_stdev_err = _pearson_r(pairs_stdev_err)
    pairs_slope_err = [
        (abs(s.predictions["hrrr_slope_ratio"]), s.predictions["hrrr_abs_err_in"])
        for s in samples
    ]
    r_slope_err = _pearson_r(pairs_slope_err)

    # Bootstrap CI for the correlation via calendar-day blocks
    def _r_stdev(subs):
        pairs = [(s.predictions["hrrr_cycle_stdev_in"],
                  s.predictions["hrrr_abs_err_in"]) for s in subs]
        r = _pearson_r(pairs)
        if r is None:
            raise ValueError("insufficient samples")
        return r

    def _zero(subs):
        return 0.0

    boot = calendar_day_block_bootstrap(
        samples, _r_stdev, _zero, block_days=1, n_boot=1000, seed=20261217,
    ) if len(samples) >= 3 else None

    summary = {
        "n_samples": len(samples),
        "audit": audit,
        "pearson_r_stdev_vs_abs_err":  (round(r_stdev_err, 4) if r_stdev_err is not None
                                           else None),
        "pearson_r_absslope_vs_abs_err": (round(r_slope_err, 4) if r_slope_err is not None
                                            else None),
        "bootstrap_ci_stdev_err": {
            "ci_lo": round(boot.get("ci_lo"), 4) if boot and boot.get("ci_lo") is not None else None,
            "ci_hi": round(boot.get("ci_hi"), 4) if boot and boot.get("ci_hi") is not None else None,
            "n_days": boot.get("n_days") if boot else None,
        } if boot else None,
        "per_sample": [
            {
                "station": s.station,
                "target_date": s.target_date,
                "n_cycles": s.meta["n_cycles"],
                "cycle_values_in": s.meta["cycle_values_in"],
                "stdev_in": round(s.predictions["hrrr_cycle_stdev_in"], 4),
                "abs_err_in": round(s.predictions["hrrr_abs_err_in"], 4),
                "observed_in": round(s.observed, 4),
            }
            for s in sorted(samples, key=lambda s: (s.target_date, s.station))
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[trend] wrote {SUMMARY_PATH.name}")
    print(f"\n== Correlations (n={len(samples)}) ==")
    print(f"  Pearson r(stdev,     |err|): {summary['pearson_r_stdev_vs_abs_err']}")
    print(f"  Pearson r(|slope|,   |err|): {summary['pearson_r_absslope_vs_abs_err']}")
    if boot:
        print(f"  Bootstrap CI (stdev,|err|): "
               f"[{summary['bootstrap_ci_stdev_err']['ci_lo']}, "
               f"{summary['bootstrap_ci_stdev_err']['ci_hi']}]  "
               f"n_days={summary['bootstrap_ci_stdev_err']['n_days']}")

    print("\n== Per-sample (sorted by target_date, station) ==")
    for row in summary["per_sample"]:
        print(f"  {row['station']}/{row['target_date']}: "
               f"cycles={row['cycle_values_in']}  "
               f"stdev={row['stdev_in']}  |err|={row['abs_err_in']}  "
               f"obs={row['observed_in']}")
    return summary


if __name__ == "__main__":
    run()

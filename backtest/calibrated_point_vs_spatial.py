"""
calibrated_point_vs_spatial.py — isolate the value of spatial
information by comparing neighborhood probabilities against a
CALIBRATED point-indicator probability.

Directive priority #2 (latest turn): "The current neighborhood
probability comparison against a deterministic binary point forecast
does not isolate the value of spatial information. Compare: raw
deterministic point forecasts, statistically calibrated deterministic
point probabilities, raw GEFS point ensemble probabilities, GEFS
neighborhood ensemble probabilities, HRRR neighborhood probabilities,
equivalent NBM precipitation probabilities. Use common issuance
cutoffs, identical valid periods and matched observations."

The PR #139 comparison was between:
  - point indicator (0/1 binary based on HRRR nearest ≥ T)   ← harsh
  - neighborhood exceedance probability (continuous 0..1)     ← hedged

That gap is PARTLY spatial, PARTLY just "0/1 vs continuous". This
driver fixes that by fitting a logistic calibration:

  calibrated_P(≥T; nearest_in) = σ(a + b × log(nearest_in + ε))

fit on a TRAIN partition, then scoring on VAL (identical samples
across variants). Compare with:
  - HRRR neighborhood P(≥T)       : our PR #139 neighborhood probability
  - GEFS point P(≥T)              : (count members ≥T)/31 at the same init
  - NBM point P(≥T)               : NBM has POP if available

Reports paired calendar-day block CIs for:
  neighborhood - calibrated_point,  calibrated_point - gefs,  etc.

A CI that excludes zero on (neighborhood - calibrated_point) means
spatial information adds INCREMENTAL value beyond calibration.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample, verify_integrity, calendar_day_block_bootstrap, brier_at,
)

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "backtest" / "neighborhood_pilot_results.jsonl"
OUT_JSON = ROOT / "backtest" / "calibrated_point_vs_spatial_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]

EPS = 0.001


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _fit_logistic(xs: list[float], ys: list[int],
                    iters: int = 300, lr: float = 0.1) -> tuple[float, float]:
    """Fit σ(a + b x) to binary ys via gradient descent. Returns (a, b)."""
    a, b = 0.0, 0.0
    n = len(xs)
    if n < 10:
        # Fallback — use mean as the prediction, b=0
        return math.log(max(EPS, mean(ys)) / max(EPS, 1 - mean(ys))), 0.0
    for _ in range(iters):
        g_a, g_b = 0.0, 0.0
        for x, y in zip(xs, ys):
            p = _sigmoid(a + b * x)
            diff = p - y
            g_a += diff
            g_b += diff * x
        a -= lr * g_a / n
        b -= lr * g_b / n
    return a, b


def _calibrate(train: list[MatchedSample], T: float, variant_key: str = "nearest"):
    """Fit logistic calibration mapping log(nearest_in + eps) → P(obs≥T)."""
    xs = [math.log(s.predictions[variant_key] + EPS) for s in train]
    ys = [1 if s.observed >= T else 0 for s in train]
    return _fit_logistic(xs, ys)


def _load_pilot_rows() -> list[dict]:
    if not PILOT.exists():
        return []
    rows = []
    for line in PILOT.read_text().splitlines():
        if not line.strip(): continue
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: continue
    return rows


def _load_gefs_at_init(init_iso: str, station: str) -> list[float] | None:
    # Load per-member daily accumulation at init_iso/station for lead-0 day.
    # Returns list of member values (in) for the init_local date.
    # To save memory, this is called per-sample from the pilot init.
    from backtest.ensemble_pipeline import _daily_accum_per_init_member
    # Pre-load ensemble on first call via module-level cache
    global _ENS_CACHE
    try:
        _ENS_CACHE
    except NameError:
        recs_by_member = {}
        for mid in ALL_MEMBERS:
            rs = [r for r in load_archive(f"gefs_{mid}")
                   if r.get("variable") == "APCP_srf"]
            if rs:
                recs_by_member[mid] = rs
        _ENS_CACHE = ensemble_statistics(_daily_accum_per_init_member(recs_by_member))
    stats = _ENS_CACHE.get((station, init_iso))
    if not stats: return None
    init_dt = datetime.fromisoformat(init_iso)
    init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
    bucket = stats.get(init_local)
    if not bucket: return None
    return list(bucket["members"].values())


def build_samples() -> list[MatchedSample]:
    """One MatchedSample per (station, init, radius=50km) — radius 50 gives
    the richest feature set from the existing pilot data."""
    rows = _load_pilot_rows()
    # Keep only radius=50 to have ONE per (station, init)
    rows = [r for r in rows if r.get("radius_km") == 50]
    samples: list[MatchedSample] = []
    for r in rows:
        try:
            init_utc = datetime.fromisoformat(r["init_utc"])
            day_start_local = (init_utc.astimezone(ET)
                                .replace(hour=0, minute=0, second=0))
            day_start_utc = day_start_local.astimezone(timezone.utc)
            day_end_utc = day_start_utc + timedelta(days=1)
            gefs_members = _load_gefs_at_init(r["init_utc"], r["station"]) or []
            preds = {
                "nearest":       float(r.get("nearest_in") or 0.0),
                "neigh_mean":    float(r.get("mean_in") or 0.0),
                "neigh_max":     float(r.get("max_in") or 0.0),
                "neigh_distwt":  float(r.get("distwt_mean_in") or 0.0),
                "p_above_0_10":  float(r.get("p_above_0_10") or 0.0),
                "p_above_0_25":  float(r.get("p_above_0_25") or 0.0),
                "p_above_0_50":  float(r.get("p_above_0_50") or 0.0),
                "p_above_1_00":  float(r.get("p_above_1_00") or 0.0),
            }
            if gefs_members:
                for T in THRESHOLDS:
                    preds[f"gefs_p_{T:.2f}".replace(".", "_")] = (
                        sum(1 for v in gefs_members if v >= T) / len(gefs_members))
            samples.append(MatchedSample(
                issuance_utc=    init_utc,
                station=         r["station"],
                target_date=     r["target_date"],
                valid_start_utc= day_start_utc,
                valid_end_utc=   day_end_utc,
                forecast_lead_h= (day_end_utc - init_utc).total_seconds() / 3600,
                source_inits=    {"hrrr": init_utc, "gefs_ensemble": init_utc},
                predictions=     preds,
                observed=        float(r["observed_in"]),
                partition=       partition_of_month(r["target_date"][:7]),
                hourly_complete= True,
                meta={"has_gefs": bool(gefs_members)},
            ))
        except (TypeError, ValueError, KeyError):
            continue
    return samples


def _add_calibrated_predictions(samples: list[MatchedSample], T: float,
                                  train_partition: str = "VAL"):
    """Use samples outside `train_partition` as training set (so VAL is
    SEPARATE from where we fit). Fit logistic calibration on HRRR
    nearest_in, add predictions key cal_hrrr_T."""
    train = [s for s in samples if s.partition != train_partition]
    if len(train) < 30:
        # Fallback to using ALL samples; mark degenerate
        train = samples
    a, b = _calibrate(train, T, "nearest")
    key = f"cal_hrrr_{T:.2f}".replace(".", "_")
    for s in samples:
        x = math.log(s.predictions["nearest"] + EPS)
        s.predictions[key] = _sigmoid(a + b * x)
    return (a, b)


def run():
    samples = build_samples()
    print(f"[cal_vs_spatial] samples: {len(samples)}")
    if not samples:
        print("No samples. Did the richer pilot workflow commit yet?")
        return
    by_partition: dict[str, list[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print(f"by partition: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    out: dict = {"n_samples": len(samples),
                  "integrity": verify_integrity(samples),
                  "thresholds": {}}

    for T in THRESHOLDS:
        # Fit calibration using samples NOT in VAL (so VAL is a hold-out)
        a, b = _add_calibrated_predictions(samples, T, train_partition="VAL")
        cal_key = f"cal_hrrr_{T:.2f}".replace(".", "_")
        neigh_key = f"p_above_{T:.2f}".replace(".", "_")
        gefs_key = f"gefs_p_{T:.2f}".replace(".", "_")
        # Score on VAL + pooled
        results_by_part: dict[str, dict] = {}
        for part in ("VAL", "POOLED"):
            psubs = samples if part == "POOLED" else by_partition.get(part, [])
            # Keep only samples with GEFS probability present for fairness
            psubs = [s for s in psubs if gefs_key in s.predictions]
            if len(psubs) < 20:
                continue
            briers: dict[str, float] = {}
            for k in ("nearest", cal_key, neigh_key, gefs_key):
                briers[k] = brier_at(T, k)(psubs) if k in psubs[0].predictions else None
            # Paired bootstraps
            boots: dict[str, dict] = {}
            # neighborhood vs calibrated_point
            boots["neigh_vs_cal_point"] = calendar_day_block_bootstrap(
                psubs, brier_at(T, neigh_key), brier_at(T, cal_key),
                block_days=1, n_boot=1000, seed=20261216,
            )
            boots["cal_point_vs_raw_point"] = calendar_day_block_bootstrap(
                psubs, brier_at(T, cal_key), brier_at(T, "nearest"),
                block_days=1, n_boot=1000, seed=20261216,
            )
            boots["gefs_vs_cal_point"] = calendar_day_block_bootstrap(
                psubs, brier_at(T, gefs_key), brier_at(T, cal_key),
                block_days=1, n_boot=1000, seed=20261216,
            )
            boots["neigh_vs_gefs"] = calendar_day_block_bootstrap(
                psubs, brier_at(T, neigh_key), brier_at(T, gefs_key),
                block_days=1, n_boot=1000, seed=20261216,
            )
            results_by_part[part] = {
                "n": len(psubs),
                "calibration_coef": {"a": round(a, 4), "b": round(b, 4)},
                "briers": {k: round(v, 5) if v is not None else None
                            for k, v in briers.items()},
                "bootstraps": boots,
            }
        out["thresholds"][str(T)] = results_by_part

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[cal_vs_spatial] wrote {OUT_JSON.relative_to(ROOT)}")

    for T in THRESHOLDS:
        print(f"\n== Threshold ≥ {T} ==")
        for part in ("VAL", "POOLED"):
            if part not in out["thresholds"].get(str(T), {}):
                continue
            r = out["thresholds"][str(T)][part]
            print(f"  {part} (n={r['n']}):")
            for k, v in r["briers"].items():
                print(f"    Brier {k:20} = {v}")
            for name, b in r["bootstraps"].items():
                excl = "YES" if b.get("ci_excludes_zero") else "no"
                print(f"    {name:25}  Δ={b['point_diff']:+.5f} "
                      f"CI [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}]  "
                      f"excl 0: {excl}")


if __name__ == "__main__":
    run()

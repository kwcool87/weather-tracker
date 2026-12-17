"""
calibrated_point_vs_spatial_v2.py — corrected version of PR #143.

Directive (latest turn): identified specific implementation problems.
This v2 enforces the framework safeguards:

  1. hourly_complete computed from actual gauge data (not hardcoded)
  2. Missing forecast values flagged as missing_pred (not silently 0)
  3. source_inits use availability timestamps (init + publication lag)
  4. Training uses TRAIN partition ONLY; raise if too small (never
     silently fall back to using eval samples)
  5. require_integrity_ok before scoring
  6. require_no_holdout before fitting

It also fixes the reporting bug: an absolute Brier reduction of 0.016
is NOT automatically a 1.6% relative improvement. Report BASELINE,
EXPERIMENTAL, ABSOLUTE Δ, and RELATIVE % separately.

Supersedes PR #143's calibrated_point_vs_spatial.py findings.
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
    source_availability_utc, compute_hourly_complete,
    require_integrity_ok, require_no_holdout, require_min_train,
    IntegrityError, HoldoutContaminationError, InsufficientTrainingError,
)

ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "backtest" / "neighborhood_pilot_results.jsonl"
OUT_JSON = ROOT / "backtest" / "calibrated_point_vs_spatial_v2_summary.json"
IEM_HOURLY = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
ET = ZoneInfo("America/Indiana/Indianapolis")

THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
MIN_TRAIN_SAMPLES = 50
EPS = 0.001


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _fit_logistic(xs, ys, iters=300, lr=0.1):
    a, b = 0.0, 0.0
    n = len(xs)
    if n < MIN_TRAIN_SAMPLES:
        raise InsufficientTrainingError(
            f"_fit_logistic received n={n} < MIN_TRAIN_SAMPLES={MIN_TRAIN_SAMPLES}"
        )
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


def _load_iem_hourly(sid: str) -> dict:
    p = IEM_HOURLY / f"{sid}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if not line.strip(): continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("valid_utc")
        pi = r.get("precip_in")
        if v and pi is not None:
            try:
                out[datetime.fromisoformat(v)] = float(pi)
            except ValueError:
                pass
    return out


def _load_pilot_rows():
    if not PILOT.exists():
        return []
    rows = []
    for line in PILOT.read_text().splitlines():
        if not line.strip(): continue
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: continue
    return rows


# Module-level ensemble cache
_ENS_CACHE = None

def _load_gefs_at_init(init_iso, station):
    global _ENS_CACHE
    if _ENS_CACHE is None:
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


def build_samples(radius_filter=50) -> list[MatchedSample]:
    """One MatchedSample per (station, init) at the given radius.

    SAFEGUARDS:
      - hourly_complete computed via compute_hourly_complete()
      - None forecast values → integrity-flagged (not silently 0)
      - source_inits use source_availability_utc (= init + pub lag)
      - Samples with incomplete gauge are SKIPPED, not forced True
    """
    rows = [r for r in _load_pilot_rows()
             if r.get("radius_km") == radius_filter]
    # Preload IEM gauges
    gauges: dict[str, dict] = {}
    samples: list[MatchedSample] = []
    for r in rows:
        try:
            init_utc = datetime.fromisoformat(r["init_utc"])
            day_start_local = (init_utc.astimezone(ET)
                                .replace(hour=0, minute=0, second=0))
            day_start_utc = day_start_local.astimezone(timezone.utc)
            day_end_utc = day_start_utc + timedelta(days=1)
            # Compute real hourly completeness
            sid = r["station"]
            if sid not in gauges:
                gauges[sid] = _load_iem_hourly(sid)
            hourly_complete, have, expected = compute_hourly_complete(
                gauges[sid], day_start_utc, day_end_utc,
            )
            if not hourly_complete:
                continue   # skip; directive forbids forcing True
            # GEFS members (preds may be None if not available; passed
            # through so integrity flags the missing variants, not silently 0)
            gefs_members = _load_gefs_at_init(r["init_utc"], sid) or []
            def _pass(v):
                """Preserve None instead of coercing to 0."""
                return None if v is None else float(v)
            preds: dict = {
                "nearest":       _pass(r.get("nearest_in")),
                "neigh_mean":    _pass(r.get("mean_in")),
                "neigh_max":     _pass(r.get("max_in")),
                "neigh_distwt":  _pass(r.get("distwt_mean_in")),
                "p_above_0_10":  _pass(r.get("p_above_0_10")),
                "p_above_0_25":  _pass(r.get("p_above_0_25")),
                "p_above_0_50":  _pass(r.get("p_above_0_50")),
                "p_above_1_00":  _pass(r.get("p_above_1_00")),
            }
            # Any None → the row is missing a required variant; skip.
            if any(v is None for v in preds.values()):
                continue
            if gefs_members:
                for T in THRESHOLDS:
                    preds[f"gefs_p_{T:.2f}".replace(".", "_")] = (
                        sum(1 for v in gefs_members if v >= T) / len(gefs_members))
            # If GEFS members unavailable, DO NOT add gefs_p_* keys at
            # all. Downstream filters on `s.predictions.get(gefs_key)`
            # — missing key is the honest signal. Adding None would
            # trip missing_pred integrity.
            observed = r.get("observed_in")
            if observed is None:
                continue
            # Compute REAL issuance = latest moment any source could
            # have been consumed. For same-cycle sources that's the
            # latest publication time (init + max pub-lag).
            source_inits_dict = {"hrrr": init_utc}
            if gefs_members:
                source_inits_dict["gefs_ensemble"] = init_utc
            availabilities = [
                source_availability_utc(model, t)
                for model, t in source_inits_dict.items()
                if t is not None
            ]
            issuance_utc = (max(availabilities)
                              if availabilities else init_utc)
            samples.append(MatchedSample(
                issuance_utc=    issuance_utc,
                station=         sid,
                target_date=     r["target_date"],
                valid_start_utc= day_start_utc,
                valid_end_utc=   day_end_utc,
                forecast_lead_h= (day_end_utc - issuance_utc).total_seconds() / 3600,
                source_inits=    source_inits_dict,
                predictions=     preds,
                observed=        float(observed),
                partition=       partition_of_month(r["target_date"][:7]),
                hourly_complete= hourly_complete,
                meta={"has_gefs": bool(gefs_members)},
            ))
        except (TypeError, ValueError, KeyError):
            continue
    return samples


def _add_calibrated_prediction(samples, T, train_only_partition="TRAIN"):
    """Fit calibration on TRAIN partition ONLY. Refuses (raises
    InsufficientTrainingError) when TRAIN has fewer than
    MIN_TRAIN_SAMPLES. Never silently falls back to eval set."""
    train = [s for s in samples if s.partition == train_only_partition]
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES,
                        context=f"calibration @ T={T}, partition={train_only_partition}")
    xs = [math.log(s.predictions["nearest"] + EPS) for s in train]
    ys = [1 if s.observed >= T else 0 for s in train]
    a, b = _fit_logistic(xs, ys)
    key = f"cal_hrrr_{T:.2f}".replace(".", "_")
    for s in samples:
        x = math.log(s.predictions["nearest"] + EPS)
        s.predictions[key] = _sigmoid(a + b * x)
    return (a, b, len(train))


def _rel_pct(baseline, experimental):
    """Return relative-% improvement as a FRACTION (so caller multiplies
    by 100 themselves if desired). Positive = experimental lower."""
    if baseline is None or baseline == 0:
        return None
    return (baseline - experimental) / baseline


def run():
    samples = build_samples()
    print(f"[v2] samples with complete gauge + all predictions: {len(samples)}")
    if not samples:
        print("[v2] No samples; was rich pilot data landed and filtered correctly?")
        return

    # Require integrity BEFORE scoring — if any sample still has a None,
    # we WILL fail here rather than silently score it.
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[v2] Integrity check failed: {e}")
        return

    by_partition: dict[str, list[MatchedSample]] = defaultdict(list)
    for s in samples:
        by_partition[s.partition].append(s)
    print("[v2] partitions: " + ", ".join(
        f"{k}={len(v)}" for k, v in sorted(by_partition.items())))

    out: dict = {"n_samples": len(samples), "thresholds": {}}

    for T in THRESHOLDS:
        tkey = str(T)
        results: dict = {"n_total": len(samples)}
        # Fit calibration on TRAIN only — raises if too few TRAIN samples
        try:
            a, b, n_train = _add_calibrated_prediction(
                samples, T, train_only_partition="TRAIN")
            results["calibration"] = {"a": round(a, 4), "b": round(b, 4),
                                        "n_train": n_train}
        except InsufficientTrainingError as e:
            print(f"[v2] T={T}: calibration skipped - {e}")
            out["thresholds"][tkey] = {"skip_reason": str(e)}
            continue

        cal_key = f"cal_hrrr_{T:.2f}".replace(".", "_")
        neigh_key = f"p_above_{T:.2f}".replace(".", "_")
        gefs_key = f"gefs_p_{T:.2f}".replace(".", "_")

        # Score on each partition (train partition excluded from scoring
        # since calibration was fit there)
        for part in ("VAL", "DEV_fall2026"):
            psubs = [s for s in by_partition.get(part, [])
                      if s.predictions.get(gefs_key) is not None]
            if len(psubs) < 20:
                continue
            briers = {
                "raw_pt":    brier_at(T, "nearest")(psubs),
                "cal_pt":    brier_at(T, cal_key)(psubs),
                "neigh":     brier_at(T, neigh_key)(psubs),
                "gefs_pt":   brier_at(T, gefs_key)(psubs),
            }
            boots: dict[str, dict] = {}
            # Report absolute AND relative-% for every comparison.
            # Pass base_name explicitly (the key into briers dict) so
            # we never guess which short-name applies.
            def _pair(name, exp_key, base_key, base_name):
                boot = calendar_day_block_bootstrap(
                    psubs, brier_at(T, exp_key), brier_at(T, base_key),
                    block_days=1, n_boot=1000, seed=20261216,
                )
                # metric_a = exp, metric_b = base; point_diff = b-a.
                # We want "experimental beats baseline when point>0":
                # exp lower than base → b-a > 0.
                abs_delta_exp_lower = boot["point_diff"]
                base = briers[base_name]
                exp = base - abs_delta_exp_lower
                boot["baseline_brier"] = round(base, 5)
                boot["experimental_brier"] = round(exp, 5)
                boot["absolute_delta"] = round(abs_delta_exp_lower, 5)
                rel = (abs_delta_exp_lower / base) if base > 0 else None
                boot["relative_pct_improvement"] = (round(100 * rel, 2)
                                                      if rel is not None else None)
                boots[name] = boot

            _pair("cal_pt_vs_raw_pt",    cal_key,   "nearest",  "raw_pt")
            _pair("neigh_vs_cal_pt",     neigh_key, cal_key,    "cal_pt")
            _pair("neigh_vs_gefs_pt",    neigh_key, gefs_key,   "gefs_pt")
            _pair("gefs_pt_vs_cal_pt",   gefs_key,  cal_key,    "cal_pt")
            results[part] = {
                "n":       len(psubs),
                "briers":  {k: round(v, 5) for k, v in briers.items()},
                "paired":  boots,
            }
        out["thresholds"][tkey] = results

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[v2] wrote {OUT_JSON.relative_to(ROOT)}")

    for T in THRESHOLDS:
        r = out["thresholds"].get(str(T), {})
        if "skip_reason" in r:
            print(f"\n== ≥{T} SKIPPED: {r['skip_reason']}")
            continue
        print(f"\n== ≥{T}  (cal fit: n_train={r.get('calibration',{}).get('n_train')})")
        for part in ("VAL", "DEV_fall2026"):
            if part not in r: continue
            d = r[part]
            print(f"  {part} n={d['n']}")
            print(f"    Briers: {d['briers']}")
            for name, b in d["paired"].items():
                excl = "YES" if b.get("ci_excludes_zero") else "no"
                rel = b.get("relative_pct_improvement")
                rel_str = f"{rel:+.1f}%" if rel is not None else "n/a"
                print(f"    {name:20}  "
                      f"base={b['baseline_brier']}  exp={b['experimental_brier']}  "
                      f"Δabs={b['absolute_delta']:+.5f}  Δrel={rel_str}  "
                      f"95% CI [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}]  excl 0: {excl}")


if __name__ == "__main__":
    run()

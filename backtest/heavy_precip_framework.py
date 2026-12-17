"""
heavy_precip_framework.py — re-verify heavy-precipitation CSI using
the shared scientific_verification framework.

Directive priority #4 (latest turn): "Re-verify heavy precipitation
detection, precipitation timing and dry weather window accuracy
using the shared scientific verification framework."

Supersedes:
  - heavy_precip_summary.json      (legacy, LEGACY_PRE_FRAMEWORK)
  - heavy_precip_v2_summary.json   (legacy row-block bootstrap)
  - heavy_precip_by_partition.json (correct selection, no framework CIs)

**What this port adds:**
- MatchedSample construction with per-model shared source_init
  (HRRR / GFS / GEFS_mean all forecast the SAME (station, init,
  target_date) with identical valid_period)
- verify_integrity enforcement (future-source, mismatched-valid,
  duplicate-prediction)
- calendar_day_block_bootstrap on CSI differences at four heavy
  thresholds (0.10, 0.25, 0.50, 1.00")

Per threshold:
  - CSI per model (HRRR, GFS, GEFS_mean) with event counts
  - Paired bootstrap of (GEFS - HRRR), (GEFS - GFS), (HRRR - GFS)
  - CI reported as calendar-day 95% block interval
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.data_partitions import partition_of_month
from backtest.scientific_verification import (
    MatchedSample, verify_integrity, calendar_day_block_bootstrap,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "heavy_precip_framework_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

MODELS = ("hrrr", "gfs", "gefs_mean")
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)


def _build_matched_samples() -> list[MatchedSample]:
    """For each (station, init_iso) where HRRR, GFS, GEFS_mean all
    produced a lead-0 (= init-day) 24h daily accumulation at ≥
    MIN_COVERAGE_HOURS, build one MatchedSample. All three models
    share the SAME init_utc (no PR #131-style cross-init pairing)."""
    daily_by_model: dict[str, dict] = {}
    for m in MODELS:
        recs = [r for r in load_archive(m) if r.get("variable") == "APCP_srf"]
        daily_by_model[m] = daily_apcp_in_per_model(recs, m)
    obs = load_observations()

    # Use HRRR as the pivot (most restrictive archive).
    samples: list[MatchedSample] = []
    for (station, init_iso), by_day_hrrr in daily_by_model["hrrr"].items():
        if station not in obs:
            continue
        init_utc = datetime.fromisoformat(init_iso)
        init_local_date = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        pivot_bucket = by_day_hrrr.get(init_local_date)
        if (not pivot_bucket
            or pivot_bucket.get("n_hours", 0) < MIN_COVERAGE_HOURS):
            continue
        # Require all three models at same (station, init, day)
        preds: dict[str, float] = {"hrrr": round(pivot_bucket["accum_in"], 4)}
        inits: dict[str, datetime] = {"hrrr": init_utc}
        missing = False
        for m in ("gfs", "gefs_mean"):
            by_day_m = daily_by_model[m].get((station, init_iso), {})
            b = by_day_m.get(init_local_date)
            if not b or b.get("n_hours", 0) < MIN_COVERAGE_HOURS:
                missing = True
                break
            preds[m] = round(b["accum_in"], 4)
            inits[m] = init_utc
        if missing:
            continue
        # Observed from daily store — skip date if obs not present
        if init_local_date not in obs.get(station, {}):
            continue
        observed = obs[station][init_local_date].get("precip_in")
        if observed is None:
            continue
        day_start_local = datetime.fromisoformat(
            init_local_date + "T00:00:00").replace(tzinfo=ET)
        day_start_utc = day_start_local.astimezone(timezone.utc)
        day_end_utc = day_start_utc + timedelta(days=1)
        samples.append(MatchedSample(
            issuance_utc=    init_utc,
            station=         station,
            target_date=     init_local_date,
            valid_start_utc= day_start_utc,
            valid_end_utc=   day_end_utc,
            forecast_lead_h= (day_end_utc - init_utc).total_seconds() / 3600,
            source_inits=    inits,
            predictions=     preds,
            observed=        float(observed),
            partition=       partition_of_month(init_local_date[:7]),
            hourly_complete= True,
        ))
    return samples


def _csi_metric(variant: str, threshold: float):
    """Return a metric_fn suitable for calendar_day_block_bootstrap.
    The "metric" we bootstrap is the NEGATIVE CSI so that
    bootstrap-helper's "lower is better" convention matches."""
    def _f(samples):
        tp = fp = fn = 0
        for s in samples:
            if variant not in s.predictions:
                continue
            f_e = s.predictions[variant] >= threshold
            o_e = s.observed >= threshold
            if f_e and o_e: tp += 1
            elif f_e and not o_e: fp += 1
            elif not f_e and o_e: fn += 1
        denom = tp + fp + fn
        if denom == 0:
            return 1.0   # degenerate: nothing happened; everyone "ties"
        csi = tp / denom
        return 1.0 - csi   # negate: lower = better
    return _f


def _event_counts(samples, variant, threshold) -> dict:
    tp = fp = fn = tn = 0
    for s in samples:
        if variant not in s.predictions:
            continue
        f_e = s.predictions[variant] >= threshold
        o_e = s.observed >= threshold
        if f_e and o_e: tp += 1
        elif f_e and not o_e: fp += 1
        elif not f_e and o_e: fn += 1
        else: tn += 1
    denom = tp + fp + fn
    csi = tp / denom if denom else None
    pod = tp / (tp + fn) if (tp + fn) else None
    far = fp / (tp + fp) if (tp + fp) else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
             "n_events": tp + fn,
             "csi": round(csi, 3) if csi is not None else None,
             "pod": round(pod, 3) if pod is not None else None,
             "far": round(far, 3) if far is not None else None}


def run():
    samples = _build_matched_samples()
    integrity = verify_integrity(samples)
    print(f"[heavy_v_fw] matched samples: {len(samples)}  "
          f"integrity_ok={integrity['ok']} issues={len(integrity['issues'])}")

    # Index by partition + pooled
    by_part: dict[str, list[MatchedSample]] = {"POOLED": samples}
    for s in samples:
        by_part.setdefault(s.partition, []).append(s)

    out: dict = {"n_total": len(samples), "integrity": integrity,
                  "partitions": {}}

    for part in ("DEV_fall2026", "VAL", "TRAIN", "POOLED"):
        psubs = by_part.get(part, [])
        if len(psubs) < 20:
            continue
        part_out = {"n": len(psubs), "thresholds": {}}
        for T in THRESHOLDS:
            cells = {m: _event_counts(psubs, m, T) for m in MODELS}
            # Three pairwise CSI bootstraps
            boots: dict[str, dict] = {}
            for (a, b) in (("gefs_mean", "hrrr"), ("gefs_mean", "gfs"),
                            ("hrrr", "gfs")):
                boots[f"{a}_vs_{b}"] = calendar_day_block_bootstrap(
                    psubs, _csi_metric(a, T), _csi_metric(b, T),
                    block_days=1, n_boot=1000, seed=20261216,
                    group_by="target_date",
                )
            part_out["thresholds"][str(T)] = {
                "n_rows":     len(psubs),
                "models":     cells,
                "bootstraps": boots,
            }
        out["partitions"][part] = part_out

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[heavy_v_fw] wrote {OUT_JSON.relative_to(ROOT)}")

    for part, pout in out["partitions"].items():
        print(f"\n=== {part} (n_rows={pout['n']}) ===")
        for T in THRESHOLDS:
            c = pout["thresholds"][str(T)]
            m = c["models"]
            n_ev = m["gefs_mean"]["n_events"]
            print(f"  ≥{T:.2f}\" (n_ev={n_ev})")
            for mdl in MODELS:
                mx = m[mdl]
                print(f"    {mdl:>10}: CSI={mx['csi']}  POD={mx['pod']}  FAR={mx['far']}")
            for name, b in c["bootstraps"].items():
                excl = "YES" if b.get("ci_excludes_zero") else "no"
                print(f"      {name:20} ΔCSI={-b['point_diff']:+.3f}  "
                      f"95% CI [{-b['ci_hi']:+.3f}, {-b['ci_lo']:+.3f}]  "
                      f"n_days={b.get('n_days','n/a')}  excl_0={excl}")


if __name__ == "__main__":
    run()

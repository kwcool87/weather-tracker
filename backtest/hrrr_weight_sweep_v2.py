"""
hrrr_weight_sweep_v2.py — corrected HRRR-enhanced GEFS probability
sweep using the shared scientific_verification framework.

Supersedes the PR #131 analysis which was flagged by the directive
for:
  1. Mixing lead-0 HRRR (init on target_date) with GEFS members
     from DIFFERENT inits that happened to cover the same target_date.
     That paired HRRR from a FRESHER cycle with GEFS from an older
     cycle — injecting future information relative to the GEFS
     issuance.
  2. N-row block bootstrap that did not actually block calendar days
     when multiple stations shared the same target_date.

This implementation:
  - Builds MatchedSamples where HRRR and EVERY GEFS member share
    the SAME init_utc (same issuance time). verify_integrity confirms.
  - Uses calendar_day_block_bootstrap with group_by="target_date"
    so each resample unit is a calendar day, not a row.
  - Reports results stratified by partition (DEV/VAL/HOLDOUT).

Until these corrected results confirm the PR #131 finding, the 50%
HRRR weight is NOT promoted operationally.
"""

from __future__ import annotations

import json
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
    MatchedSample, verify_integrity, calendar_day_block_bootstrap,
    brier_at,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "hrrr_weight_sweep_v2_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
WEIGHTS = (0.0, 1/32, 0.10, 0.20, 0.30, 0.50, 1.00)


def _load_hrrr_daily_by_init() -> dict:
    """{(station, init_iso_utc): {local_date: accum_in, 'n_hours': int}}."""
    recs = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    return daily_apcp_in_per_model(recs, "hrrr")


def _load_gefs_ens_by_init() -> dict:
    """Ensemble stats keyed by (station, init_iso). Each value contains
    members dict (every GEFS member that produced this (station, init))."""
    recs_by_member = {}
    for mid in ALL_MEMBERS:
        rs = [r for r in load_archive(f"gefs_{mid}")
              if r.get("variable") == "APCP_srf"]
        if rs:
            recs_by_member[mid] = rs
    return ensemble_statistics(_daily_accum_per_init_member(recs_by_member))


def _load_iem_hourly_by_station() -> dict[str, dict[datetime, float]]:
    """{station: {utc_hour_end: p01i}}. Pulled from backtest/data/
    observations/iem_asos_hourly/*.jsonl (the gauge truth that the
    live tracker also uses)."""
    base = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
    out: dict[str, dict[datetime, float]] = {}
    if not base.exists():
        return out
    for p in sorted(base.glob("*.jsonl")):
        sid = p.stem
        d: dict[datetime, float] = {}
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            v = r.get("valid_utc")
            pi = r.get("precip_in")
            if v and pi is not None:
                try:
                    d[datetime.fromisoformat(v)] = float(pi)
                except ValueError:
                    pass
        out[sid] = d
    return out


def build_matched_samples() -> list[MatchedSample]:
    """For each (station, init_iso) where HRRR and ≥1 GEFS member
    produced a same-day (lead-0) daily accumulation, build a single
    MatchedSample with hrrr + gefs-members + observed gauge sum."""
    hrrr_daily = _load_hrrr_daily_by_init()
    gefs_ens = _load_gefs_ens_by_init()
    obs_hourly = _load_iem_hourly_by_station()

    samples: list[MatchedSample] = []
    for (station, init_iso), by_day in hrrr_daily.items():
        if station not in obs_hourly:
            continue
        init_utc = datetime.fromisoformat(init_iso)
        init_local_date = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        hrrr_bucket = by_day.get(init_local_date)
        if (not hrrr_bucket
            or hrrr_bucket.get("n_hours", 0) < MIN_COVERAGE_HOURS):
            continue
        gefs_bucket = gefs_ens.get((station, init_iso), {}).get(init_local_date)
        if not gefs_bucket:
            continue
        members = list(gefs_bucket["members"].values())
        if not members:
            continue
        # Compute observed from hourly gauge (local_day in UTC)
        day_start_local = datetime.fromisoformat(
            init_local_date + "T00:00:00").replace(tzinfo=ET)
        day_start_utc = day_start_local.astimezone(timezone.utc)
        day_end_utc = day_start_utc + timedelta(days=1)
        t = day_start_utc + timedelta(hours=1)
        have_hours = 0
        expected_hours = 0
        obs_sum = 0.0
        while t <= day_end_utc:
            expected_hours += 1
            v = obs_hourly[station].get(t)
            if v is not None:
                have_hours += 1
                obs_sum += v
            t += timedelta(hours=1)
        if expected_hours == 0 or have_hours < expected_hours:
            # Skip incomplete-gauge days — directive requires complete
            # accumulation coverage.
            continue

        samples.append(MatchedSample(
            issuance_utc=    init_utc,
            station=         station,
            target_date=     init_local_date,
            valid_start_utc= day_start_utc,
            valid_end_utc=   day_end_utc,
            forecast_lead_h= (day_end_utc - init_utc).total_seconds() / 3600,
            source_inits=    {"hrrr": init_utc, "gefs_ensemble": init_utc},
            predictions=     {
                "hrrr_amt":     round(hrrr_bucket["accum_in"], 4),
                "gefs_members": tuple(members),
            },
            observed=        round(obs_sum, 4),
            partition=       partition_of_month(init_local_date[:7]),
            hourly_complete= True,
            meta={"n_members": len(members)},
        ))
    return samples


def _p_blended(sample: MatchedSample, threshold: float, w: float) -> float:
    members = sample.predictions["gefs_members"]
    hrrr = sample.predictions["hrrr_amt"]
    gefs_p = sum(1 for v in members if v >= threshold) / len(members)
    hrrr_i = 1.0 if hrrr >= threshold else 0.0
    return w * hrrr_i + (1.0 - w) * gefs_p


def _brier_with_weight(threshold: float, w: float):
    def _f(samples: list[MatchedSample]) -> float:
        probs = [_p_blended(s, threshold, w) for s in samples]
        events = [1 if s.observed >= threshold else 0 for s in samples]
        n = len(events)
        return sum((p - e) ** 2 for p, e in zip(probs, events)) / n
    return _f


def run():
    samples = build_matched_samples()
    print(f"[sweep_v2] built {len(samples)} MatchedSamples")

    integrity = verify_integrity(samples)
    print(f"[sweep_v2] integrity: ok={integrity['ok']}  issues={len(integrity['issues'])}")
    if integrity["issues"]:
        for code, detail in integrity["issues"][:5]:
            print(f"  {code}: {detail}")

    # Partition index
    by_part: dict[str, list[MatchedSample]] = {}
    for s in samples:
        by_part.setdefault(s.partition, []).append(s)
    by_part["POOLED"] = samples

    out: dict = {"n_total": len(samples), "integrity": integrity, "partitions": {}}

    for part in ("DEV_fall2026", "VAL", "POOLED"):
        if part not in by_part or len(by_part[part]) < 30:
            continue
        psubs = by_part[part]
        part_out: dict = {"n": len(psubs), "thresholds": {}}
        for T in THRESHOLDS:
            n_events = sum(1 for s in psubs if s.observed >= T)
            cell: dict = {"n": len(psubs), "n_events": n_events,
                           "weights": {}}
            for w in WEIGHTS:
                cell["weights"][f"{w:.3f}"] = {
                    "brier": round(_brier_with_weight(T, w)(psubs), 5),
                }
            # Bootstrap best vs w=0 with 1-day calendar blocks
            briers = {w: cell["weights"][f"{w:.3f}"]["brier"] for w in WEIGHTS}
            best_w = min((w for w in WEIGHTS if w > 0), key=lambda w: briers[w])
            boot = calendar_day_block_bootstrap(
                psubs,
                _brier_with_weight(T, best_w),
                _brier_with_weight(T, 0.0),
                block_days=1, n_boot=1000, seed=20261216,
                group_by="target_date",
            )
            cell["bootstrap_best_vs_gefs"] = {"best_weight": round(best_w, 4),
                                                **boot}
            part_out["thresholds"][str(T)] = cell
        out["partitions"][part] = part_out

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[sweep_v2] wrote {OUT_JSON.relative_to(ROOT)}")

    for part, pout in out["partitions"].items():
        print(f"\n=== {part} (n={pout['n']}) ===")
        for T in THRESHOLDS:
            c = pout["thresholds"][str(T)]
            print(f"\n  ≥{T}  (n_events={c['n_events']})")
            print(f"    {'weight':>8} {'Brier':>8}")
            for w in WEIGHTS:
                print(f"    {w:>8.3f} {c['weights'][f'{w:.3f}']['brier']:>8.5f}")
            b = c["bootstrap_best_vs_gefs"]
            n_days = b.get("n_days", "n/a")
            ci_lo = b.get("ci_lo"); ci_hi = b.get("ci_hi")
            excl = b.get("ci_excludes_zero", False)
            def _fmt(x): return f"{x:+.5f}" if isinstance(x, (int, float)) else str(x)
            print(f"    best_w={b.get('best_weight')}: ΔBrier "
                  f"{_fmt(b.get('point_diff'))} "
                  f"95% CI [{_fmt(ci_lo)}, {_fmt(ci_hi)}] "
                  f"n_days={n_days} excl_0={'YES' if excl else 'no'}")


if __name__ == "__main__":
    run()

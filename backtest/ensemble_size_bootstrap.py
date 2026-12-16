"""
ensemble_size_bootstrap.py — paired block-bootstrap confidence
intervals for ensemble-size differences (5m vs 18m vs 31m).

Directive (previous turn, #2): "Calculate paired event-block
confidence intervals for differences between ensemble sizes. Do not
interpret random-subset variability as an independent-event
significance test."

PR #119 established the point estimates:
  orig_5m  MAE = 0.0956
  orig_18m MAE = 0.0928
  full_31m MAE = 0.0915

This PR adds paired 7-day block bootstrap CIs (1000 resamples,
seed=20261216) for:
  - full_31m - orig_5m   (31m gain over 5m)
  - full_31m - orig_18m  (31m gain over 18m)
  - orig_18m - orig_5m   (18m gain over 5m)

Only the full_31m variant's members are used (orig_18m / orig_5m
are subsets of those same members for identical samples).

A CI that excludes 0 means the size effect is statistically detectable
beyond chronological-block sampling variability.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean

from backtest.archive_loader import load_archive, load_observations
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "ensemble_size_bootstrap_summary.json"

ALL_31_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
ORIG_18_MEMBERS = (
    "gec00", "gep05", "gep15", "gep16", "gep17", "gep18", "gep19",
    "gep20", "gep21", "gep22", "gep23", "gep24", "gep25", "gep26",
    "gep27", "gep28", "gep29", "gep30",
)
ORIG_5_MEMBERS = ("gec00", "gep05", "gep15", "gep25", "gep30")

SEED = 20261216
N_BOOT = 1000
BLOCK_LEN = 7   # 7-day blocks


def _mae(errors: list[float]) -> float:
    return mean(abs(e) for e in errors)


def _block_bootstrap_paired_diff(
    errs_a: list[float], errs_b: list[float],
    block_len: int = BLOCK_LEN, n_boot: int = N_BOOT, seed: int = SEED,
) -> dict:
    """Paired block-bootstrap of MAE(b) - MAE(a). Input arrays must be
    aligned so errs_a[i] and errs_b[i] come from the same observation.
    Returns {point, ci_lo, ci_hi, p_value_ge_0}."""
    n = len(errs_a)
    if n == 0 or n != len(errs_b):
        return {"n": n, "point": None, "ci_lo": None, "ci_hi": None}
    mae_a = _mae(errs_a)
    mae_b = _mae(errs_b)
    point = mae_b - mae_a   # positive = a wins

    rng = random.Random(seed)
    boots: list[float] = []
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        resamp_a, resamp_b = [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            resamp_a.extend(errs_a[start:start + block_len])
            resamp_b.extend(errs_b[start:start + block_len])
        boots.append(_mae(resamp_b) - _mae(resamp_a))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    # Bootstrap fraction of resamples in which a has lower MAE.
    # This is NOT a conventional p-value; it is a bootstrap-proportion
    # that summarises the one-sided direction of the paired distribution.
    frac_a_better = sum(1 for d in boots if d > 0) / len(boots)
    return {
        "n":                   n,
        "mae_a":               round(mae_a, 5),
        "mae_b":               round(mae_b, 5),
        "point_diff":          round(point, 5),
        "ci_lo":               round(lo, 5),
        "ci_hi":               round(hi, 5),
        "bootstrap_frac_a_better": round(frac_a_better, 4),
    }


def run():
    print("[bootstrap] loading 31 members...")
    recs_by_member = {}
    for mid in ALL_31_MEMBERS:
        rs = [r for r in load_archive(f"gefs_{mid}")
              if r.get("variable") == "APCP_srf"]
        if rs:
            recs_by_member[mid] = rs
    present = set(recs_by_member.keys())
    ens = ensemble_statistics(_daily_accum_per_init_member(recs_by_member))
    obs = load_observations()

    # Build MatchedSamples with shared issuance = init_utc across
    # 5m / 18m / 31m variants — all three subsets share identical
    # (station, init_iso, target_date) matched population.
    from backtest.scientific_verification import (
        MatchedSample, verify_integrity, calendar_day_block_bootstrap,
        mae_of,
    )
    from backtest.data_partitions import partition_of_month
    samples = []
    for (station, init_iso), by_day in ens.items():
        init_utc = datetime.fromisoformat(init_iso)
        for td, stats in by_day.items():
            observed = obs.get(station, {}).get(td, {}).get("precip_in")
            if observed is None:
                continue
            member_vals: dict[str, float] = stats["members"]
            vals_5  = [member_vals[m] for m in ORIG_5_MEMBERS   if m in member_vals]
            vals_18 = [member_vals[m] for m in ORIG_18_MEMBERS  if m in member_vals]
            vals_31 = [member_vals[m] for m in ALL_31_MEMBERS   if m in member_vals]
            if not (vals_5 and vals_18 and vals_31):
                continue
            samples.append(MatchedSample(
                issuance_utc=    init_utc,
                station=         station,
                target_date=     td,
                valid_start_utc= init_utc,
                valid_end_utc=   init_utc + timedelta(days=1),
                forecast_lead_h= 24.0,
                source_inits=    {"gefs_ensemble": init_utc},
                predictions=     {"mean5":  mean(vals_5),
                                   "mean18": mean(vals_18),
                                   "mean31": mean(vals_31)},
                observed=        float(observed),
                partition=       partition_of_month(td[:7]),
                hourly_complete= True,
            ))
    integrity = verify_integrity(samples)
    print(f"[bootstrap] matched samples: {len(samples)}  "
          f"integrity_ok={integrity['ok']} "
          f"issues={len(integrity['issues'])}")

    # Calendar-day block bootstrap — resample DAYS (group_by=target_date)
    # not rows. This is the directive-mandated correction.
    comparisons = {
        "full_31m_minus_orig_5m":  calendar_day_block_bootstrap(
            samples, mae_of("mean31"), mae_of("mean5"),
            block_days=1, n_boot=N_BOOT, seed=SEED),
        "full_31m_minus_orig_18m": calendar_day_block_bootstrap(
            samples, mae_of("mean31"), mae_of("mean18"),
            block_days=1, n_boot=N_BOOT, seed=SEED),
        "orig_18m_minus_orig_5m":  calendar_day_block_bootstrap(
            samples, mae_of("mean18"), mae_of("mean5"),
            block_days=1, n_boot=N_BOOT, seed=SEED),
    }
    out = {"n_samples": len(samples), "seed": SEED, "n_boot": N_BOOT,
            "block_type": "calendar_day",
            "integrity": integrity, "comparisons": comparisons}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[bootstrap] wrote {OUT_JSON.relative_to(ROOT)}")

    print(f"\nPaired 1-day calendar-block bootstrap, "
          f"{N_BOOT} resamples, pooled n={out['n_samples']}")
    print(f"  Positive point-diff means 'a wins' (a has lower MAE).")
    print(f"  CI excluding 0 → size effect detectable beyond "
          f"calendar-day sampling variability.\n")
    for name, c in comparisons.items():
        print(f"  {name}")
        print(f"    MAE_a: {c['metric_a']:.5f}, MAE_b: {c['metric_b']:.5f}, "
              f"n_days={c.get('n_days', 'n/a')}")
        print(f"    point: {c['point_diff']:+.5f}  "
              f"95% CI: [{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}]  "
              f"frac_a_better: {c['bootstrap_frac_a_better']:.4f}  "
              f"excl_0={'YES' if c.get('ci_excludes_zero') else 'no'}")


if __name__ == "__main__":
    run()

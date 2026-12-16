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

    # Build pairs: for each (station, init, target_date), compute
    # MAE_error for each of orig_5m, orig_18m, full_31m using the
    # same member_values. Sort chronologically within station.
    paired: dict[str, dict[tuple, dict]] = {}
    for (station, init_iso), by_day in ens.items():
        for td, stats in by_day.items():
            observed = obs.get(station, {}).get(td, {}).get("precip_in")
            if observed is None:
                continue
            member_vals: dict[str, float] = stats["members"]
            # Compute the ensemble-mean per variant (members are still
            # paired with the same obs)
            vals_5 = [member_vals[m] for m in ORIG_5_MEMBERS if m in member_vals]
            vals_18 = [member_vals[m] for m in ORIG_18_MEMBERS if m in member_vals]
            vals_31 = [member_vals[m] for m in ALL_31_MEMBERS if m in member_vals]
            if not (vals_5 and vals_18 and vals_31):
                continue
            key = (station, init_iso, td)
            paired.setdefault(station, {})[key] = {
                "obs": float(observed),
                "mean5": mean(vals_5),
                "mean18": mean(vals_18),
                "mean31": mean(vals_31),
            }
    print(f"[bootstrap] matched samples: "
          f"{sum(len(v) for v in paired.values())}")

    # Flatten to chronological-ordered arrays per station then pool
    all_pairs: list[tuple] = []
    for station in sorted(paired.keys()):
        keys_sorted = sorted(paired[station].keys(),
                              key=lambda k: (k[2], k[1]))
        for k in keys_sorted:
            all_pairs.append(paired[station][k])
    errs_5 = [p["mean5"] - p["obs"] for p in all_pairs]
    errs_18 = [p["mean18"] - p["obs"] for p in all_pairs]
    errs_31 = [p["mean31"] - p["obs"] for p in all_pairs]
    print(f"[bootstrap] pooled n = {len(errs_5)}")

    comparisons = {
        "full_31m_minus_orig_5m":  _block_bootstrap_paired_diff(errs_31, errs_5),
        "full_31m_minus_orig_18m": _block_bootstrap_paired_diff(errs_31, errs_18),
        "orig_18m_minus_orig_5m":  _block_bootstrap_paired_diff(errs_18, errs_5),
    }
    out = {"n": len(errs_5), "seed": SEED, "block_len": BLOCK_LEN,
            "n_boot": N_BOOT, "comparisons": comparisons}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[bootstrap] wrote {OUT_JSON.relative_to(ROOT)}")

    print(f"\nPaired 7-day block bootstrap, 1000 resamples, pooled "
          f"n={len(errs_5)}")
    print(f"  Positive point-diff means 'a wins' (a has lower MAE).")
    print(f"  CI excluding 0 → size effect detectable beyond "
          f"block-sampling variability.\n")
    for name, c in comparisons.items():
        print(f"  {name}")
        print(f"    MAE_a: {c['mae_a']:.5f}, MAE_b: {c['mae_b']:.5f}")
        print(f"    point: {c['point_diff']:+.5f}  "
              f"95% CI: [{c['ci_lo']:+.5f}, {c['ci_hi']:+.5f}]  "
              f"frac_a_better: {c['bootstrap_frac_a_better']:.4f}")


if __name__ == "__main__":
    run()

"""
ensemble_31m_subsets.py — full 31-member GEFS verification with random-
subset sampling to distinguish ENSEMBLE SIZE effects from specific-
member effects.

Directive #2: "Test multiple randomly selected smaller ensemble
subsets to distinguish ensemble-size effects from specific-member
effects. Compare five-member, 18-member and 31-member ensembles on
identical samples."

Ensembles compared on IDENTICAL (station, target_date) samples:
  - FULL 31m (gec00 + gep01..gep30)
  - ORIG 18m (the original gec00 + gep05 + gep15-30 subset)
  - ORIG 5m  (the original pilot 5 members)
  - 10 RANDOM 5m subsets (seed=20261216+{0..9})
  - 10 RANDOM 18m subsets (seed=20261216+{100..109})

Metrics per ensemble variant, pooled across stations × dates:
  - deterministic MAE (ensemble MEAN vs observed daily accum)
  - CRPS (discrete-ensemble, dx grid)
  - Brier@0.01  (P(wet))
  - Brier@0.10, 0.25, 0.50, 1.00  (exceedance probabilities)
  - Brier skill vs climatology (base rate = wet-day frequency)
  - reliability (deciles of P(wet) → observed frequency)
  - sharpness (mean variance across ensemble members)
  - heavy precip detection rate at ≥0.50" (TP, FP, FN, CSI)

This isolates: when going from 5m to 31m improves a metric, is it
because MORE members (pure size effect) or because the specific
extra members (e.g., gep15-30) happen to be the useful ones?

The random-subset means give a null distribution against which the
ORIG 5m / ORIG 18m can be compared.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

from backtest.archive_loader import load_archive, load_observations
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics, EXCEEDANCE_THRESHOLDS,
)
from backtest.precip_metrics import brier

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "ensemble_31m_subsets_summary.json"

SEED = 20261216
N_RANDOM_SUBSETS = 10

ALL_31_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
ORIG_18_MEMBERS = (
    "gec00", "gep05", "gep15", "gep16", "gep17", "gep18", "gep19",
    "gep20", "gep21", "gep22", "gep23", "gep24", "gep25", "gep26",
    "gep27", "gep28", "gep29", "gep30",
)
ORIG_5_MEMBERS = ("gec00", "gep05", "gep15", "gep25", "gep30")


def _load_members(member_ids):
    recs = {}
    for mid in member_ids:
        recs[mid] = [r for r in load_archive(f"gefs_{mid}")
                     if r.get("variable") == "APCP_srf"]
    return recs


def _crps_discrete(members: list[float], observed: float,
                    dx: float = 0.02, xmax: float = 5.0) -> float:
    """CRPS for an equally-weighted discrete ensemble using the
    integral form ∫ (F(x) - H(x - obs))^2 dx."""
    if not members:
        return 0.0
    sorted_m = sorted(members)
    n = len(sorted_m)
    crps = 0.0
    x = 0.0
    while x <= xmax:
        # Empirical CDF at x
        rank = 0
        for v in sorted_m:
            if v <= x:
                rank += 1
            else:
                break
        f = rank / n
        h = 1.0 if x >= observed else 0.0
        crps += (f - h) ** 2 * dx
        x += dx
    return crps


def _subset_stats(member_ids: list[str],
                    members_recs: dict,
                    obs: dict) -> dict:
    """Compute ensemble statistics for a given member subset on the
    SHARED (station, target_date) sample where obs is present."""
    sub_recs = {mid: members_recs[mid] for mid in member_ids
                 if mid in members_recs}
    if not sub_recs:
        return {"n": 0}

    ens = ensemble_statistics(_daily_accum_per_init_member(sub_recs))

    pairs: list[dict] = []
    for station, station_obs in obs.items():
        for (st, init_iso), by_day in ens.items():
            if st != station:
                continue
            for target_date, stats in by_day.items():
                if target_date not in station_obs:
                    continue
                observed = station_obs[target_date].get("precip_in")
                if observed is None:
                    continue
                pairs.append({
                    "station":    station,
                    "init_iso":   init_iso,
                    "target":     target_date,
                    "observed":   float(observed),
                    "ens_mean":   stats["ens_mean"],
                    "ens_stdev":  stats["ens_stdev"],
                    "ens_members": list(stats["members"].values()),
                    # Exceedance keys are stored as p_above_X_YY (dot
                    # replaced with underscore in ensemble_pipeline.py).
                    "p_wet":      stats.get("p_wet",
                                             stats.get("p_above_0_01", 0.0)),
                    "p_010":      stats.get("p_above_0_10", 0.0),
                    "p_025":      stats.get("p_above_0_25", 0.0),
                    "p_050":      stats.get("p_above_0_50", 0.0),
                    "p_100":      stats.get("p_above_1_00", 0.0),
                })
    return {"n": len(pairs), "pairs": pairs}


def _summarise_pairs(pairs: list[dict], base_rate_wet: float) -> dict:
    if not pairs:
        return {"n": 0}
    n = len(pairs)
    mae = mean(abs(p["ens_mean"] - p["observed"]) for p in pairs)
    bias = mean(p["ens_mean"] - p["observed"] for p in pairs)
    crps = mean(_crps_discrete(p["ens_members"], p["observed"]) for p in pairs)
    brier_wet = brier([p["p_wet"] for p in pairs],
                       [1.0 if p["observed"] >= 0.01 else 0.0 for p in pairs])
    # Brier skill vs climatology: BS_clim is Brier when P = base_rate
    bs_clim = sum((base_rate_wet - (1.0 if p["observed"] >= 0.01 else 0.0)) ** 2
                   for p in pairs) / n
    brier_skill_wet = 1.0 - brier_wet / bs_clim if bs_clim > 0 else None
    # Heavy precip at 0.50"
    tp = sum(1 for p in pairs if p["p_050"] >= 0.5 and p["observed"] >= 0.50)
    fp = sum(1 for p in pairs if p["p_050"] >= 0.5 and p["observed"] < 0.50)
    fn = sum(1 for p in pairs if p["p_050"] < 0.5 and p["observed"] >= 0.50)
    csi_050 = tp / (tp + fp + fn) if (tp + fp + fn) else None
    # Reliability (10 bins)
    bins: dict[int, list] = defaultdict(list)
    for p in pairs:
        b = min(9, int(p["p_wet"] * 10))
        bins[b].append(1.0 if p["observed"] >= 0.01 else 0.0)
    reliability = {
        b: {"mean_prob": (b + 0.5) / 10, "obs_freq": mean(vs), "n": len(vs)}
        for b, vs in bins.items()
    }
    # Sharpness = mean ensemble spread
    sharpness = mean(p["ens_stdev"] for p in pairs)
    return {
        "n":              n,
        "mae_in":         round(mae, 4),
        "bias_in":        round(bias, 4),
        "crps":           round(crps, 4),
        "brier_wet":      round(brier_wet, 4),
        "brier_skill_wet": round(brier_skill_wet, 4) if brier_skill_wet is not None else None,
        "brier_010":      round(brier([p["p_010"] for p in pairs],
                                        [1.0 if p["observed"] >= 0.10 else 0.0 for p in pairs]), 4),
        "brier_025":      round(brier([p["p_025"] for p in pairs],
                                        [1.0 if p["observed"] >= 0.25 else 0.0 for p in pairs]), 4),
        "brier_050":      round(brier([p["p_050"] for p in pairs],
                                        [1.0 if p["observed"] >= 0.50 else 0.0 for p in pairs]), 4),
        "brier_100":      round(brier([p["p_100"] for p in pairs],
                                        [1.0 if p["observed"] >= 1.00 else 0.0 for p in pairs]), 4),
        "heavy_050": {
            "tp": tp, "fp": fp, "fn": fn,
            "csi": round(csi_050, 3) if csi_050 is not None else None,
        },
        "reliability": reliability,
        "sharpness_in": round(sharpness, 4),
    }


def _sample_identical_keys(variants_pairs: dict[str, list[dict]]
                             ) -> dict[str, list[dict]]:
    """Restrict every variant's pairs to the INTERSECTION of
    (station, init, target) keys across variants."""
    keys_per_variant = []
    for name, pairs in variants_pairs.items():
        keys = {(p["station"], p["init_iso"], p["target"]) for p in pairs}
        keys_per_variant.append(keys)
    shared = set.intersection(*keys_per_variant) if keys_per_variant else set()
    return {
        name: [p for p in pairs
                if (p["station"], p["init_iso"], p["target"]) in shared]
        for name, pairs in variants_pairs.items()
    }


def run():
    members_31_recs = _load_members(ALL_31_MEMBERS)
    present = [m for m, recs in members_31_recs.items() if recs]
    print(f"[31m_subsets] members with data: {len(present)}/{len(ALL_31_MEMBERS)}")
    obs = load_observations()

    rng = random.Random(SEED)
    random_5_subsets = [
        tuple(rng.sample(present, 5)) for _ in range(N_RANDOM_SUBSETS)
    ]
    random_18_subsets = [
        tuple(rng.sample(present, 18)) for _ in range(N_RANDOM_SUBSETS)
    ]

    variants = {
        "full_31m": present,
        "orig_18m": [m for m in ORIG_18_MEMBERS if m in present],
        "orig_5m":  [m for m in ORIG_5_MEMBERS if m in present],
    }
    for i, sub in enumerate(random_5_subsets):
        variants[f"rand5_{i}"] = list(sub)
    for i, sub in enumerate(random_18_subsets):
        variants[f"rand18_{i}"] = list(sub)

    variants_pairs: dict[str, list[dict]] = {}
    for name, mids in variants.items():
        s = _subset_stats(mids, members_31_recs, obs)
        variants_pairs[name] = s.get("pairs", [])
        print(f"  {name:12} {len(mids):3} members, {s.get('n', 0):4} pairs")

    # Restrict to intersection — identical samples across variants
    shared_pairs = _sample_identical_keys(variants_pairs)
    sample_sizes = {name: len(pairs) for name, pairs in shared_pairs.items()}
    unique_sizes = set(sample_sizes.values())
    print(f"\n[31m_subsets] shared sample sizes: {unique_sizes}")

    # Base rate from the full_31m variant's shared set (same for all)
    full_pairs = shared_pairs["full_31m"]
    base_rate_wet = (sum(1 for p in full_pairs if p["observed"] >= 0.01)
                      / len(full_pairs) if full_pairs else 0.0)

    summaries: dict[str, dict] = {}
    for name, pairs in shared_pairs.items():
        summaries[name] = _summarise_pairs(pairs, base_rate_wet)

    # Aggregate stats for the random subset families
    rand5_mae = [summaries[f"rand5_{i}"]["mae_in"] for i in range(N_RANDOM_SUBSETS)]
    rand18_mae = [summaries[f"rand18_{i}"]["mae_in"] for i in range(N_RANDOM_SUBSETS)]
    rand5_crps = [summaries[f"rand5_{i}"]["crps"] for i in range(N_RANDOM_SUBSETS)]
    rand18_crps = [summaries[f"rand18_{i}"]["crps"] for i in range(N_RANDOM_SUBSETS)]
    rand5_brier = [summaries[f"rand5_{i}"]["brier_wet"] for i in range(N_RANDOM_SUBSETS)]
    rand18_brier = [summaries[f"rand18_{i}"]["brier_wet"] for i in range(N_RANDOM_SUBSETS)]

    summaries["_random_5m_distribution"] = {
        "mae_mean":   round(mean(rand5_mae), 4),
        "mae_stdev":  round(pstdev(rand5_mae), 4) if len(rand5_mae) > 1 else None,
        "crps_mean":  round(mean(rand5_crps), 4),
        "crps_stdev": round(pstdev(rand5_crps), 4) if len(rand5_crps) > 1 else None,
        "brier_wet_mean": round(mean(rand5_brier), 4),
        "brier_wet_stdev": round(pstdev(rand5_brier), 4) if len(rand5_brier) > 1 else None,
    }
    summaries["_random_18m_distribution"] = {
        "mae_mean":   round(mean(rand18_mae), 4),
        "mae_stdev":  round(pstdev(rand18_mae), 4) if len(rand18_mae) > 1 else None,
        "crps_mean":  round(mean(rand18_crps), 4),
        "crps_stdev": round(pstdev(rand18_crps), 4) if len(rand18_crps) > 1 else None,
        "brier_wet_mean": round(mean(rand18_brier), 4),
        "brier_wet_stdev": round(pstdev(rand18_brier), 4) if len(rand18_brier) > 1 else None,
    }

    report = {
        "seed":            SEED,
        "n_random_subsets": N_RANDOM_SUBSETS,
        "n_shared_pairs":  len(full_pairs),
        "base_rate_wet":   round(base_rate_wet, 4),
        "members_available_count": len(present),
        "summaries":       summaries,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {OUT_JSON.relative_to(ROOT)}")

    print(f"\n{'='*80}")
    print(f"Pooled on {len(full_pairs)} shared (station, init, target) samples; "
          f"base rate wet = {base_rate_wet:.3f}")
    print(f"{'='*80}")
    print(f"{'Variant':<18} {'n_mem':>5} {'MAE':>7} {'Bias':>7} {'CRPS':>7} "
          f"{'Brier_wet':>10} {'BSS_wet':>8} {'Brier_050':>10} {'CSI_050':>8}")
    for name in ("full_31m", "orig_18m", "orig_5m"):
        s = summaries[name]
        mem_count = len(variants[name])
        bss = s.get("brier_skill_wet")
        bss_str = f"{bss:.3f}" if bss is not None else "n/a"
        csi = s.get("heavy_050", {}).get("csi")
        csi_str = f"{csi:.3f}" if csi is not None else "n/a"
        print(f"{name:<18} {mem_count:>5} "
              f"{s['mae_in']:>7.4f} {s['bias_in']:>+7.4f} {s['crps']:>7.4f} "
              f"{s['brier_wet']:>10.4f} {bss_str:>8} "
              f"{s['brier_050']:>10.4f} {csi_str:>8}")
    print()
    print(f"  Random 5m null:   MAE  {summaries['_random_5m_distribution']['mae_mean']:.4f} "
          f"± {(summaries['_random_5m_distribution']['mae_stdev'] or 0):.4f}, "
          f"CRPS {summaries['_random_5m_distribution']['crps_mean']:.4f} ± "
          f"{(summaries['_random_5m_distribution']['crps_stdev'] or 0):.4f}, "
          f"Brier_wet {summaries['_random_5m_distribution']['brier_wet_mean']:.4f}")
    print(f"  Random 18m null:  MAE  {summaries['_random_18m_distribution']['mae_mean']:.4f} "
          f"± {(summaries['_random_18m_distribution']['mae_stdev'] or 0):.4f}, "
          f"CRPS {summaries['_random_18m_distribution']['crps_mean']:.4f} ± "
          f"{(summaries['_random_18m_distribution']['crps_stdev'] or 0):.4f}, "
          f"Brier_wet {summaries['_random_18m_distribution']['brier_wet_mean']:.4f}")


if __name__ == "__main__":
    run()

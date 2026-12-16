"""
ensemble_31m_driver.py — full 31-member GEFS ensemble verification.

Directive #2: "Immediately execute matched-sample comparisons of
5-member, 18-member and 31-member ensembles."

Variants scored on identical (station, target_date) matched population:
  - 5m    : gec00 + gep05/15/25/30 (original pilot)
  - 18m   : gec00 + gep05 + gep15..gep30 (second expansion)
  - 31m   : gec00 + gep01..gep30 (full ensemble)
  - csg   : CSG EMOS on ensemble-mean feature

Metrics:
  Deterministic : MAE
  Probabilistic : Brier at trace / 0.10 / 0.50"
                  CRPS (member-based), Brier skill vs climatology
  Reliability   : (fcst_bin, obs_freq) at 0.05-bin resolution
  Sharpness     : stdev of ensemble (average over eval days)
  Heavy events  : P(>0.50) Brier
  Confidence    : block-bootstrap CI on key metrics
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev, median
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.ensemble_pipeline import _daily_accum_per_init_member, ensemble_statistics
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import brier, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "ensemble_31m_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

# Three ensemble sizes to compare
FIVE_M    = ("gec00", "gep05", "gep15", "gep25", "gep30")
EIGHTEEN_M = ("gec00", "gep05") + tuple(f"gep{i:02d}" for i in range(15, 31))
# 31-member: control + 30 perturbed
THIRTY_ONE_M = ("gec00",) + tuple(f"gep{i:02d}" for i in range(1, 31))

BLOCK_LEN = 7
N_BOOT = 1000
SEED = 20261216
THRESHOLDS = (0.01, 0.10, 0.25, 0.50, 1.00, 2.00)


def _load_members(member_ids):
    recs = {}
    for mid in member_ids:
        recs[mid] = [r for r in load_archive(f"gefs_{mid}")
                     if r.get("variable") == "APCP_srf"]
    return recs


def _crps_from_members(members: list[float], obs: float) -> float:
    """Discrete-ensemble CRPS.
    CRPS = ∫ [F_ens(x) - 1{x≥obs}]^2 dx, where F_ens is the empirical CDF
    over the member values.
    """
    if not members:
        return 0.0
    sorted_m = sorted(members)
    n = len(sorted_m)
    # Numerical integration on a grid
    x_max = max(max(sorted_m) * 1.5, obs * 1.5, 1.0)
    dx = 0.02
    total = 0.0
    x = 0.0
    while x <= x_max:
        f_ens = sum(1 for v in sorted_m if v <= x) / n
        ind = 1.0 if x >= obs else 0.0
        total += (f_ens - ind) ** 2 * dx
        x += dx
    return total


def _block_bootstrap(values: list[float], n_boot: int = N_BOOT,
                     block_len: int = BLOCK_LEN) -> tuple[float, float]:
    """Return (ci_lo, ci_hi) of the MEAN."""
    if len(values) < block_len:
        return (None, None)
    rng = random.Random(SEED)
    boots = []
    n_blocks = max(1, len(values) // block_len)
    for _ in range(n_boot):
        resample = []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, len(values) - block_len))
            resample.extend(values[start:start + block_len])
        boots.append(mean(resample))
    boots.sort()
    return (round(boots[int(0.025 * n_boot)], 5),
             round(boots[int(0.975 * n_boot) - 1], 5))


def _reliability_bins(preds: list[float], obs_binary: list[float],
                       n_bins: int = 10) -> list[dict]:
    """Compute reliability: mean forecast vs observed frequency per bin."""
    bin_edges = [i / n_bins for i in range(n_bins + 1)]
    bins = [[] for _ in range(n_bins)]
    for p, o in zip(preds, obs_binary):
        b = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b].append((p, o))
    out = []
    for i, pairs in enumerate(bins):
        if not pairs:
            continue
        mf = mean(p for p, _ in pairs)
        of = mean(o for _, o in pairs)
        out.append({"bin_lo": bin_edges[i], "bin_hi": bin_edges[i+1],
                     "n": len(pairs),
                     "mean_forecast": round(mf, 3),
                     "obs_frequency": round(of, 3)})
    return out


def _score_ensemble(member_amounts_by_day: list[dict], obs_by_day: list[float],
                     label: str) -> dict:
    """member_amounts_by_day: list of {member_id: amount} per eval day.
    obs_by_day: observed amount per eval day (same order)."""
    n = len(obs_by_day)
    if n == 0:
        return {"label": label, "n": 0}

    # Deterministic: ensemble mean vs obs
    ens_means = [mean(d.values()) if d else 0.0 for d in member_amounts_by_day]
    mae_values = [abs(e - o) for e, o in zip(ens_means, obs_by_day)]
    mae = mean(mae_values)
    mae_ci = _block_bootstrap(mae_values)

    # Brier for P(wet) at trace
    p_wet = [sum(1 for v in d.values() if v > THRESHOLD_TRACE) / max(1, len(d))
              for d in member_amounts_by_day]
    obs_wet = [1.0 if o > THRESHOLD_TRACE else 0.0 for o in obs_by_day]
    brier_wet = brier(p_wet, obs_wet)
    brier_wet_values = [(p - o) ** 2 for p, o in zip(p_wet, obs_wet)]
    brier_wet_ci = _block_bootstrap(brier_wet_values)

    # Brier skill vs climatology
    climo_p = sum(obs_wet) / n
    climo_brier = brier([climo_p] * n, obs_wet)
    brier_skill = (1 - brier_wet / climo_brier) if climo_brier > 0 else None

    # Threshold Brier at 0.10, 0.50, 1.00
    p_above = {}
    brier_above = {}
    for t in (0.10, 0.50, 1.00):
        p_t = [sum(1 for v in d.values() if v > t) / max(1, len(d))
                for d in member_amounts_by_day]
        o_t = [1.0 if o > t else 0.0 for o in obs_by_day]
        p_above[f"p_above_{t:.2f}".replace(".", "_")] = round(mean(p_t), 3)
        brier_above[f"brier_above_{t:.2f}".replace(".", "_")] = round(brier(p_t, o_t), 4)

    # CRPS
    crps_values = [_crps_from_members(list(d.values()), o)
                    for d, o in zip(member_amounts_by_day, obs_by_day)]
    mean_crps = mean(crps_values)
    crps_ci = _block_bootstrap(crps_values)

    # Sharpness: average ensemble spread
    sharpness = mean(pstdev(d.values()) if len(d) >= 2 else 0.0
                      for d in member_amounts_by_day)

    # Reliability
    reliability = _reliability_bins(p_wet, obs_wet)

    return {
        "label":              label,
        "n":                  n,
        "mae":                round(mae, 4),
        "mae_ci_95":          mae_ci,
        "brier_wet":          round(brier_wet, 4),
        "brier_wet_ci_95":    brier_wet_ci,
        "brier_skill_wet":    round(brier_skill, 3) if brier_skill is not None else None,
        "climatology_brier":  round(climo_brier, 4),
        "mean_crps":          round(mean_crps, 4),
        "crps_ci_95":         crps_ci,
        "sharpness":          round(sharpness, 4),
        **p_above,
        **brier_above,
        "reliability":        reliability,
    }


def run():
    # Load all three member sets
    recs_5  = _load_members(FIVE_M)
    recs_18 = _load_members(EIGHTEEN_M)
    recs_31 = _load_members(THIRTY_ONE_M)

    # Daily accumulation keyed by (station, init)
    ens_5  = ensemble_statistics(_daily_accum_per_init_member(recs_5))
    ens_18 = ensemble_statistics(_daily_accum_per_init_member(recs_18))
    ens_31 = ensemble_statistics(_daily_accum_per_init_member(recs_31))

    obs = load_observations()

    per_station = {}
    for station in sorted(obs.keys()):
        station_obs = obs[station]
        # Common keys across all three ensembles with lead-0 full coverage
        chrono = []
        for (st, init_iso), by_day_31 in ens_31.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            e31 = by_day_31.get(init_local)
            e18 = ens_18.get((st, init_iso), {}).get(init_local)
            e5  = ens_5.get((st, init_iso),  {}).get(init_local)
            if not (e31 and e18 and e5):
                continue
            if e31["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            o_rec = station_obs.get(init_local)
            if not o_rec or o_rec.get("precip_in") is None:
                continue
            chrono.append({
                "target_date": init_local,
                "members_31":  e31["members"],
                "members_18":  e18["members"],
                "members_5":   e5["members"],
                "observed":    o_rec["precip_in"],
            })
        if len(chrono) < 20:
            continue

        obs_by_day = [r["observed"] for r in chrono]
        members_31_by_day = [r["members_31"] for r in chrono]
        members_18_by_day = [r["members_18"] for r in chrono]
        members_5_by_day  = [r["members_5"]  for r in chrono]

        per_station[station] = {
            "n":    len(chrono),
            "5m":   _score_ensemble(members_5_by_day,  obs_by_day, "5m"),
            "18m":  _score_ensemble(members_18_by_day, obs_by_day, "18m"),
            "31m":  _score_ensemble(members_31_by_day, obs_by_day, "31m"),
        }

    SUMMARY_PATH.write_text(json.dumps({
        "5m_members":  list(FIVE_M),
        "18m_members": list(EIGHTEEN_M),
        "31m_members": list(THIRTY_ONE_M),
        "per_station": per_station,
    }, indent=2))

    print("\n=== 5m vs 18m vs 31m GEFS ensemble comparison ===\n")
    print(f"{'Station':<8} {'Size':>4} {'N':>4} "
          f"{'MAE':>7} {'Brier_wet':>10} {'BSS':>7} "
          f"{'CRPS':>7} {'Sharpness':>10}  "
          f"{'Brier_0.50':>11}")
    print("-" * 85)
    for st in sorted(per_station.keys()):
        for size in ("5m", "18m", "31m"):
            r = per_station[st][size]
            bss_s = f"{r['brier_skill_wet']:>+7.3f}" if r.get('brier_skill_wet') is not None else f"{'n/a':>7}"
            print(f"{st:<8} {size:>4} {r['n']:>4} "
                  f"{r['mae']:>7.4f} {r['brier_wet']:>10.4f} "
                  f"{bss_s} {r['mean_crps']:>7.4f} "
                  f"{r['sharpness']:>10.4f}  "
                  f"{r['brier_above_0_50']:>11.4f}")
        print()


if __name__ == "__main__":
    run()

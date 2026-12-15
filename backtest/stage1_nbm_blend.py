"""
stage1_nbm_blend.py — blend two-stage logistic Stage-1 P(wet) with NBM-PoP.

Produces per-station Brier at lead 0 for the two individual probabilistic
forecasts and three blends:

  - equal blend   : 0.5 * p_stage1 + 0.5 * p_nbm
  - skill blend   : weighted by 1/Brier_train, shrunk toward equal
  - calibrated    : Platt-scaled convex blend (single logistic learned
                    walk-forward on training)

Walk-forward per station; training uses only (target_date < current).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from backtest.archive_loader import load_archive, load_observations
from backtest.multimodel_nbm_pop import _daily_p_wet_from_nbm, _lead_zero_p as _lead_zero_p_nbm
from backtest.precip_harness import daily_apcp_in, THRESHOLD_TRACE
from backtest.precip_metrics import brier
from backtest.two_stage_driver import _station_rows_for_leadzero
from backtest.two_stage_precip import walk_forward_two_stage

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "stage1_nbm_blend_summary.json"
ROWS_LOG     = ROOT / "backtest" / "stage1_nbm_blend_rows.jsonl"

MIN_TRAIN_N = 25
SHRINK_K    = 20
REG_BRIER   = 0.02


def _platt_fit(preds_a: list[float], preds_b: list[float], obs: list[float]) -> tuple[float, float]:
    """
    Fit a Platt-style convex blend f = sigma(w0 + w1*p_a + w2*p_b), return
    (w0, w1, w2). Mini IRLS, 20 iterations max, L2=0.5.
    """
    if not preds_a:
        return (0.0, 1.0, 1.0)
    n = len(preds_a)
    # Gradient-descent logistic with L2
    w0, w1, w2 = 0.0, 1.0, 1.0
    lr = 0.1
    l2 = 0.5
    for _ in range(80):
        g0 = l2 * w0
        g1 = l2 * w1
        g2 = l2 * w2
        for pa, pb, y in zip(preds_a, preds_b, obs):
            z = w0 + w1 * pa + w2 * pb
            z = max(-30.0, min(30.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - y
            g0 += err
            g1 += err * pa
            g2 += err * pb
        w0 -= lr * g0 / n
        w1 -= lr * g1 / n
        w2 -= lr * g2 / n
    return (w0, w1, w2)


def _platt_predict(coefs: tuple[float, float, float], p_a: float, p_b: float) -> float:
    w0, w1, w2 = coefs
    z = w0 + w1 * p_a + w2 * p_b
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def run():
    # Stage-1 P(wet) per (station, target_date) from logistic two-stage
    archive_hrrr = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily_hrrr = daily_apcp_in(archive_hrrr)
    obs = load_observations()

    stage1_p = defaultdict(dict)  # {station: {target_date: p}}
    for station in sorted(obs.keys()):
        rows = _station_rows_for_leadzero(daily_hrrr, station)
        if not rows:
            continue
        scored = walk_forward_two_stage(rows, obs[station], threshold=THRESHOLD_TRACE)
        for s in scored:
            if s.get("p_wet") is not None:
                stage1_p[station][s["target_date"]] = s["p_wet"]

    # NBM-PoP per (station, target_date)
    archive_nbm = [r for r in load_archive("nbm") if r.get("variable") == "APCP_srf"]
    daily_nbm = _daily_p_wet_from_nbm(archive_nbm)

    nbm_p = defaultdict(dict)
    for station in sorted(obs.keys()):
        for d, p in _lead_zero_p_nbm(daily_nbm, station).items():
            nbm_p[station][d] = p

    # Per-station walk-forward blending
    per_station: dict = {}
    all_rows: list[dict] = []

    for station in sorted(obs.keys()):
        if station not in stage1_p or station not in nbm_p:
            continue
        station_obs = obs[station]
        common = sorted(
            set(stage1_p[station].keys())
            & set(nbm_p[station].keys())
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(common) < MIN_TRAIN_N + 10:
            continue

        # Build (station, target_date) training rows in chronological order
        stage1_train = []
        nbm_train = []
        obs_train = []
        preds_rec = {
            "stage1": [], "nbm": [],
            "equal_blend": [], "skill_blend": [], "platt_blend": [],
        }
        obs_eval = []
        rows: list[dict] = []
        for i, d in enumerate(common):
            p_s = stage1_p[station][d]
            p_n = nbm_p[station][d]
            o_wet = 1.0 if station_obs[d]["precip_in"] > THRESHOLD_TRACE else 0.0

            if i < MIN_TRAIN_N:
                # Still accumulating training samples
                stage1_train.append(p_s)
                nbm_train.append(p_n)
                obs_train.append(o_wet)
                continue

            # Blends
            p_equal = 0.5 * p_s + 0.5 * p_n

            brier_s = sum((a - b) ** 2 for a, b in zip(stage1_train, obs_train)) / len(obs_train)
            brier_n = sum((a - b) ** 2 for a, b in zip(nbm_train,    obs_train)) / len(obs_train)
            w_s_raw = 1.0 / (brier_s + REG_BRIER)
            w_n_raw = 1.0 / (brier_n + REG_BRIER)
            alpha = len(obs_train) / (len(obs_train) + SHRINK_K)
            w_s = alpha * w_s_raw / (w_s_raw + w_n_raw) + (1 - alpha) * 0.5
            w_n = 1.0 - w_s
            p_skill = w_s * p_s + w_n * p_n

            coefs = _platt_fit(stage1_train, nbm_train, obs_train)
            p_platt = _platt_predict(coefs, p_s, p_n)

            preds_rec["stage1"].append(p_s)
            preds_rec["nbm"].append(p_n)
            preds_rec["equal_blend"].append(p_equal)
            preds_rec["skill_blend"].append(p_skill)
            preds_rec["platt_blend"].append(p_platt)
            obs_eval.append(o_wet)

            rows.append({
                "station": station, "target_date": d,
                "p_stage1": round(p_s, 4),
                "p_nbm":    round(p_n, 4),
                "p_equal":  round(p_equal, 4),
                "p_skill":  round(p_skill, 4),
                "p_platt":  round(p_platt, 4),
                "observed_wet": o_wet,
                "n_train": i,
            })

            # Update running training sets
            stage1_train.append(p_s)
            nbm_train.append(p_n)
            obs_train.append(o_wet)

        all_rows.extend(rows)
        if len(obs_eval) < 10:
            continue

        per_station[station] = {
            "n": len(obs_eval),
            "brier_stage1":     round(brier(preds_rec["stage1"], obs_eval),     4),
            "brier_nbm":        round(brier(preds_rec["nbm"],    obs_eval),     4),
            "brier_equal":      round(brier(preds_rec["equal_blend"], obs_eval), 4),
            "brier_skill":      round(brier(preds_rec["skill_blend"], obs_eval), 4),
            "brier_platt":      round(brier(preds_rec["platt_blend"], obs_eval), 4),
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "summary":  per_station,
    }, indent=2))

    print("\n=== Stage-1 × NBM-PoP blended Brier at lead 0 ===\n")
    print(f"{'Station':<8} {'N':>4} {'Stage1':>8} {'NBM':>8} {'Equal':>8} "
          f"{'Skill':>8} {'Platt':>8}  Winner")
    print("-" * 68)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        bl = {
            "Stage1": r["brier_stage1"], "NBM": r["brier_nbm"],
            "Equal":  r["brier_equal"],  "Skill": r["brier_skill"],
            "Platt":  r["brier_platt"],
        }
        best = min(bl, key=bl.get)
        print(f"{st:<8} {r['n']:>4} {bl['Stage1']:>8.4f} {bl['NBM']:>8.4f} "
              f"{bl['Equal']:>8.4f} {bl['Skill']:>8.4f} {bl['Platt']:>8.4f}  "
              f"{best}")


if __name__ == "__main__":
    run()

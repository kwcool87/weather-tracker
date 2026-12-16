"""
matched_temperature_nbm.py — matched-sample HRRR vs NBM head-to-head
temperature comparison (lead 0) at the 4 replica ASOS stations.

Directive: "Continue matched-sample comparisons against external
benchmarks, particularly BAM, NWS and NBM."

Variants:
  hrrr_raw        : HRRR daily high/low from TMP_2m archive
  nbm_raw         : NBM daily high/low from TMP_2m archive (PR #50 driver)
  hrrr_v1b        : HRRR + walk-forward unconditional mean bias
  nbm_v1b         : NBM  + walk-forward unconditional mean bias

Scored on the shared matched population of days where both HRRR and
NBM have daily aggregates AND a valid observation.

Paired block-bootstrap (BLOCK_LEN=7, 1000 resamples) comparing
hrrr_v1b vs nbm_v1b (the operational best versions of each).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.conditional_bias_temperature import _daily_tmp_from_hrrr as _daily_tmp_hrrr
from backtest.nbm_temperature_driver import _daily_tmp_from_nbm

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "matched_temp_nbm_summary.json"
ROWS_LOG     = ROOT / "backtest" / "matched_temp_nbm_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 25
BLOCK_LEN = 7
N_BOOT = 1000
SEED = 20261216


def _lead_zero_variable(daily: dict, station: str, var: str) -> dict[str, float]:
    """{target_date: value} at lead 0 where init_local_day == target_date."""
    out = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket:
            continue
        out[init_local] = bucket[var]
    return out


def _walk_forward_v1b(ordered: list[dict]) -> list[float]:
    """Apply walk-forward unconditional bias to forecast given observed.
    ordered: [{forecast, observed}, ...] in chronological order.
    Returns v1b forecast for each row (or raw if training set <MIN_TRAIN_N).
    """
    out = []
    biases = []
    for r in ordered:
        if len(biases) < MIN_TRAIN_N:
            out.append(r["forecast"])
        else:
            mean_bias = mean(biases)
            out.append(r["forecast"] - mean_bias)
        biases.append(r["forecast"] - r["observed"])
    return out


def _mae(errs):
    return sum(abs(e) for e in errs) / len(errs) if errs else 0.0


def _block_bootstrap_diff(a, b, block_len=BLOCK_LEN, n_boot=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    n = len(a)
    if n < block_len:
        block_len = 1
    diffs = []
    point_diff = _mae(a) - _mae(b)
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        ra, rb = [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            ra.extend(a[start:start + block_len])
            rb.extend(b[start:start + block_len])
        diffs.append(_mae(ra) - _mae(rb))
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot) - 1]
    if point_diff < 0:
        p_count = sum(1 for d in diffs if d >= 0)
    elif point_diff > 0:
        p_count = sum(1 for d in diffs if d <= 0)
    else:
        p_count = n_boot
    return {"point_diff": round(point_diff, 3),
            "ci_95_lo":   round(lo, 3),
            "ci_95_hi":   round(hi, 3),
            "p_bootstrap": round(min(1.0, 2 * p_count / n_boot), 4)}


def run():
    hrrr_arch = load_archive("hrrr")
    nbm_arch  = load_archive("nbm")
    hrrr_daily = _daily_tmp_hrrr(hrrr_arch)
    nbm_daily  = _daily_tmp_from_nbm(nbm_arch)
    obs = load_observations()

    all_rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        per_station[station] = {}
        for variable, obs_key in (("high_f", "high"), ("low_f", "low")):
            hrrr_fx = _lead_zero_variable(hrrr_daily, station, variable)
            nbm_fx  = _lead_zero_variable(nbm_daily,  station, variable)
            common = sorted(
                set(hrrr_fx.keys()) & set(nbm_fx.keys())
                & {d for d, r in station_obs.items() if r.get(obs_key) is not None}
            )
            if len(common) < MIN_TRAIN_N + 10:
                continue

            # Build chronological ordered lists
            hrrr_ordered = [{"forecast": hrrr_fx[d], "observed": station_obs[d][obs_key]}
                            for d in common]
            nbm_ordered  = [{"forecast": nbm_fx[d],  "observed": station_obs[d][obs_key]}
                            for d in common]
            hrrr_v1b_preds = _walk_forward_v1b(hrrr_ordered)
            nbm_v1b_preds  = _walk_forward_v1b(nbm_ordered)

            # Score only post-training (idx >= MIN_TRAIN_N)
            raw_h_errs, raw_n_errs = [], []
            v1b_h_errs, v1b_n_errs = [], []
            for i, d in enumerate(common):
                if i < MIN_TRAIN_N:
                    continue
                o = station_obs[d][obs_key]
                raw_h_errs.append(hrrr_fx[d] - o)
                raw_n_errs.append(nbm_fx[d]  - o)
                v1b_h_errs.append(hrrr_v1b_preds[i] - o)
                v1b_n_errs.append(nbm_v1b_preds[i]  - o)
                all_rows.append({
                    "station": station, "variable": variable, "target_date": d,
                    "hrrr_raw": round(hrrr_fx[d], 2), "nbm_raw": round(nbm_fx[d], 2),
                    "hrrr_v1b": round(hrrr_v1b_preds[i], 2),
                    "nbm_v1b":  round(nbm_v1b_preds[i], 2),
                    "observed": o,
                })

            if len(raw_h_errs) < 10:
                continue

            ci = _block_bootstrap_diff(
                [abs(e) for e in v1b_h_errs], [abs(e) for e in v1b_n_errs])

            per_station[station][variable] = {
                "n":              len(raw_h_errs),
                "hrrr_raw_mae":   round(_mae(raw_h_errs), 3),
                "nbm_raw_mae":    round(_mae(raw_n_errs), 3),
                "hrrr_v1b_mae":   round(_mae(v1b_h_errs), 3),
                "nbm_v1b_mae":    round(_mae(v1b_n_errs), 3),
                "hrrr_raw_bias":  round(mean(raw_h_errs), 3),
                "nbm_raw_bias":   round(mean(raw_n_errs), 3),
                "hrrr_v1b_vs_nbm_v1b": ci,
            }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "min_train_n": MIN_TRAIN_N,
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Matched temperature head-to-head: HRRR vs NBM (lead 0) ===\n")
    print(f"{'Var':<7} {'Station':<8} {'N':>4} {'HRRRraw':>8} {'NBMraw':>7} "
          f"{'HRRRv1b':>8} {'NBMv1b':>7}  {'Δ(HRRRv1b-NBMv1b)':>19} {'p':>6}")
    print("-" * 95)
    for variable in ("high_f", "low_f"):
        for st in sorted(per_station.keys()):
            r = per_station[st].get(variable)
            if not r:
                continue
            ci = r["hrrr_v1b_vs_nbm_v1b"]
            ci_s = f"{ci['point_diff']:+.3f} [{ci['ci_95_lo']:+.3f},{ci['ci_95_hi']:+.3f}]"
            print(f"{variable:<7} {st:<8} {r['n']:>4} "
                  f"{r['hrrr_raw_mae']:>8.3f} {r['nbm_raw_mae']:>7.3f} "
                  f"{r['hrrr_v1b_mae']:>8.3f} {r['nbm_v1b_mae']:>7.3f}  "
                  f"{ci_s:>19} {ci['p_bootstrap']:>6.3f}")
        print()


if __name__ == "__main__":
    run()

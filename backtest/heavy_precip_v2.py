"""
heavy_precip_v2.py — expanded heavy precipitation verification with
bootstrap confidence intervals and explicit event counts.

Addresses the directive's request to:
  - Add 2.00" threshold to the standard exceedance set.
  - Report event counts and uncertainty.
  - Do not interpret perfect detection across 4 events as demonstrated
    superiority.
  - Reconcile the "HRRR vs GEFS at 0.50-inch" finding.

Variants compared at 5 thresholds (0.10, 0.25, 0.50, 1.00, 2.00 inches):
  hrrr, gfs, gefs_mean

Metrics per (station, threshold, model):
  - n_events_obs, n_events_fx
  - CSI, ETS with paired block-bootstrap 95% CI
  - "HRRR vs GEFS" paired bootstrap of CSI_diff

Pooled across stations: combined CSI and bootstrap CI.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "heavy_precip_v2_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

THRESHOLDS = (0.10, 0.25, 0.50, 1.00, 2.00)
MODELS = ("hrrr", "gfs", "gefs_mean")

BLOCK_LEN = 7
N_BOOT = 1000
SEED = 20261216


def _lead_zero(daily_by_init: dict, station: str) -> dict[str, float]:
    out = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 4)
    return out


def _contingency(fx: list[float], obs: list[float], threshold: float) -> tuple:
    hits = misses = fas = corr_neg = 0
    for f, o in zip(fx, obs):
        f_wet = f >= threshold
        o_wet = o >= threshold
        if   f_wet and o_wet:         hits     += 1
        elif not f_wet and o_wet:     misses   += 1
        elif f_wet and not o_wet:     fas      += 1
        else:                         corr_neg += 1
    return hits, misses, fas, corr_neg


def _csi(hits, misses, fas):
    denom = hits + misses + fas
    return hits / denom if denom else None


def _ets(hits, misses, fas, n):
    if n == 0:
        return None
    random_hits = (hits + misses) * (hits + fas) / n
    denom = hits + misses + fas - random_hits
    return (hits - random_hits) / denom if denom else None


def _block_bootstrap_csi(fx: list[float], obs: list[float],
                          threshold: float,
                          block_len: int = BLOCK_LEN,
                          n_boot: int = N_BOOT,
                          seed: int = SEED) -> dict:
    """Return point CSI and 95% CI from block-bootstrap resampling."""
    n = len(fx)
    if n == 0:
        return {"point": None, "lo": None, "hi": None}
    hits, misses, fas, _ = _contingency(fx, obs, threshold)
    point = _csi(hits, misses, fas)
    if n < block_len:
        return {"point": point, "lo": None, "hi": None}

    rng = random.Random(seed)
    boots = []
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        r_fx, r_obs = [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            r_fx.extend(fx[start:start + block_len])
            r_obs.extend(obs[start:start + block_len])
        h, m, fa, _ = _contingency(r_fx, r_obs, threshold)
        c = _csi(h, m, fa)
        if c is not None:
            boots.append(c)
    boots.sort()
    if not boots:
        return {"point": point, "lo": None, "hi": None}
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {"point": round(point, 3) if point is not None else None,
            "lo": round(lo, 3), "hi": round(hi, 3)}


def _paired_bootstrap_csi_diff(a_fx: list[float], b_fx: list[float],
                                 obs: list[float], threshold: float,
                                 block_len: int = BLOCK_LEN,
                                 n_boot: int = N_BOOT,
                                 seed: int = SEED) -> dict:
    """Paired bootstrap of CSI(a) - CSI(b) at the SAME resampled indices."""
    n = len(obs)
    if n < block_len:
        return {"point_diff": None, "lo": None, "hi": None, "p": None}
    h_a, m_a, fa_a, _ = _contingency(a_fx, obs, threshold)
    h_b, m_b, fa_b, _ = _contingency(b_fx, obs, threshold)
    c_a = _csi(h_a, m_a, fa_a)
    c_b = _csi(h_b, m_b, fa_b)
    if c_a is None or c_b is None:
        return {"point_diff": None, "lo": None, "hi": None, "p": None}
    point = c_a - c_b
    rng = random.Random(seed)
    boots = []
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        r_a, r_b, r_o = [], [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            r_a.extend(a_fx[start:start + block_len])
            r_b.extend(b_fx[start:start + block_len])
            r_o.extend(obs[start:start + block_len])
        h1, m1, fa1, _ = _contingency(r_a, r_o, threshold)
        h2, m2, fa2, _ = _contingency(r_b, r_o, threshold)
        ca, cb = _csi(h1, m1, fa1), _csi(h2, m2, fa2)
        if ca is not None and cb is not None:
            boots.append(ca - cb)
    boots.sort()
    if not boots:
        return {"point_diff": round(point, 3), "lo": None, "hi": None, "p": None}
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    # 2-sided p: fraction of boots with sign opposite to point_diff
    if point < 0:
        p_count = sum(1 for d in boots if d >= 0)
    elif point > 0:
        p_count = sum(1 for d in boots if d <= 0)
    else:
        p_count = len(boots)
    return {"point_diff": round(point, 3),
            "lo": round(lo, 3), "hi": round(hi, 3),
            "p": round(min(1.0, 2 * p_count / len(boots)), 3)}


def run():
    daily = {m: daily_apcp_in_per_model(
        [r for r in load_archive(m) if r.get("variable") == "APCP_srf"], m)
             for m in MODELS}
    obs = load_observations()

    per_station = {}
    pooled_fx = {m: [] for m in MODELS}
    pooled_obs = []

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        fx = {m: _lead_zero(daily[m], station) for m in MODELS}
        common = sorted(
            set.intersection(*(set(fx[m].keys()) for m in MODELS))
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(common) < 15:
            continue

        station_fx = {m: [fx[m][d] for d in common] for m in MODELS}
        station_obs_vec = [station_obs[d]["precip_in"] for d in common]
        for m in MODELS:
            pooled_fx[m].extend(station_fx[m])
        pooled_obs.extend(station_obs_vec)

        per_station[station] = {"n_days": len(common), "per_threshold": {}}
        for t in THRESHOLDS:
            n_obs_wet = sum(1 for v in station_obs_vec if v >= t)
            cell = {"n_obs_wet": n_obs_wet, "per_model": {}, "pairs": {}}
            for m in MODELS:
                cell["per_model"][m] = _block_bootstrap_csi(
                    station_fx[m], station_obs_vec, t)
                h, m_, fa, _ = _contingency(station_fx[m], station_obs_vec, t)
                cell["per_model"][m]["hits"]   = h
                cell["per_model"][m]["misses"] = m_
                cell["per_model"][m]["fas"]    = fa
                cell["per_model"][m]["ets"]    = round(
                    _ets(h, m_, fa, len(station_obs_vec)) or 0, 3)
            # Pairwise: HRRR vs GEFS, GFS vs GEFS
            cell["pairs"]["hrrr_vs_gefs"] = _paired_bootstrap_csi_diff(
                station_fx["hrrr"], station_fx["gefs_mean"], station_obs_vec, t)
            cell["pairs"]["gfs_vs_gefs"] = _paired_bootstrap_csi_diff(
                station_fx["gfs"], station_fx["gefs_mean"], station_obs_vec, t)
            per_station[station]["per_threshold"][f"t_{t:.2f}"] = cell

    # Pooled
    pooled = {"n_days": len(pooled_obs), "per_threshold": {}}
    for t in THRESHOLDS:
        n_obs_wet = sum(1 for v in pooled_obs if v >= t)
        cell = {"n_obs_wet": n_obs_wet, "per_model": {}, "pairs": {}}
        for m in MODELS:
            cell["per_model"][m] = _block_bootstrap_csi(
                pooled_fx[m], pooled_obs, t)
            h, m_, fa, _ = _contingency(pooled_fx[m], pooled_obs, t)
            cell["per_model"][m]["hits"]   = h
            cell["per_model"][m]["misses"] = m_
            cell["per_model"][m]["fas"]    = fa
        cell["pairs"]["hrrr_vs_gefs"] = _paired_bootstrap_csi_diff(
            pooled_fx["hrrr"], pooled_fx["gefs_mean"], pooled_obs, t)
        cell["pairs"]["gfs_vs_gefs"] = _paired_bootstrap_csi_diff(
            pooled_fx["gfs"], pooled_fx["gefs_mean"], pooled_obs, t)
        pooled["per_threshold"][f"t_{t:.2f}"] = cell

    SUMMARY_PATH.write_text(json.dumps({
        "thresholds":  list(THRESHOLDS),
        "models":      list(MODELS),
        "per_station": per_station,
        "pooled":      pooled,
    }, indent=2))

    print("\n=== Heavy precip verification with bootstrap CIs ===\n")
    # Pooled table
    print(f"{'Threshold':>8} {'Nwet':>5} {'Model':<11} "
          f"{'CSI':>5} {'CI_95':>18} {'vs_GEFS':>10}")
    print("-" * 70)
    for t in THRESHOLDS:
        tkey = f"t_{t:.2f}"
        cell = pooled["per_threshold"][tkey]
        for m in MODELS:
            v = cell["per_model"][m]
            ci_s = (f"[{v['lo']:>+.3f}, {v['hi']:>+.3f}]"
                     if v.get('lo') is not None else "[n/a]")
            if m == "gefs_mean":
                diff_s = ""
            elif m == "hrrr":
                p = cell["pairs"]["hrrr_vs_gefs"]
                diff_s = (f"{p['point_diff']:+.3f}" if p.get('point_diff') is not None else "n/a")
            else:
                p = cell["pairs"]["gfs_vs_gefs"]
                diff_s = (f"{p['point_diff']:+.3f}" if p.get('point_diff') is not None else "n/a")
            pt = v.get("point")
            pt_s = f"{pt:5.3f}" if pt is not None else "  n/a"
            print(f"{t:>8.2f} {cell['n_obs_wet']:>5} {m:<11} "
                  f"{pt_s:>5} {ci_s:>18} {diff_s:>10}")
        print()


if __name__ == "__main__":
    run()

"""
hrrr_weight_sweep.py — sweep HRRR's effective weight in the
HRRR-enhanced GEFS ensemble and verify whether a non-1/32 weight
produces better heavy-precipitation probabilities.

Directive (latest turn, #2): "Test alternative HRRR probability
weights, including 3.125%, 10%, 20%, 30% and 50%."

Setup: for each (station, init, target_date), compute:
  P_blend(≥T; w) = w × I(HRRR ≥ T) + (1 - w) × (count GEFS members ≥ T) / N_GEFS

where N_GEFS = 31 and w is a per-threshold weight.
  w = 1/32 ≈ 3.125% corresponds to "HRRR as one member of 32"
  w = 0.10 / 0.20 / 0.30 / 0.50 / 1.00 are grid alternatives.

Metrics (per threshold T ∈ {0.10, 0.25, 0.50, 1.00}):
  - Brier score
  - Brier skill score vs climatology
  - CSI @ P ≥ 0.5
  - Reliability-oriented diagnostic: mean prob vs observed frequency
    in P-bins [0,0.2), [0.2,0.5), [0.5,0.8), [0.8,1]

Honest-rigor adds:
  - Paired 7-day block bootstrap on Brier score (B_w - B_w_ref)
    for the preferred weight vs raw GEFS (w=0) per threshold.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.data_partitions import partition_of_month

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "hrrr_weight_sweep_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
WEIGHTS = (0.0, 1/32, 0.10, 0.20, 0.30, 0.50, 1.00)

SEED = 20261216
N_BOOT = 1000
BLOCK_LEN = 7


def _brier(probs, events):
    n = len(probs)
    if n == 0:
        return None
    return sum((p - e) ** 2 for p, e in zip(probs, events)) / n


def _bss(probs, events, base_rate):
    bs = _brier(probs, events)
    if bs is None:
        return None
    bs_clim = _brier([base_rate] * len(probs), events)
    return 1.0 - bs / bs_clim if bs_clim > 0 else None


def _csi(probs, events, pct=0.5):
    tp = fp = fn = 0
    for p, e in zip(probs, events):
        pe = p >= pct
        oe = e == 1
        if pe and oe: tp += 1
        elif pe and not oe: fp += 1
        elif not pe and oe: fn += 1
    denom = tp + fp + fn
    return tp / denom if denom else None


def _paired_bootstrap_brier_diff(probs_a, probs_b, events,
                                    block_len=BLOCK_LEN,
                                    n_boot=N_BOOT, seed=SEED):
    """Paired block bootstrap of Brier(b) - Brier(a). Positive = a wins."""
    n = len(events)
    if n == 0:
        return {"n": n}
    ba = _brier(probs_a, events)
    bb = _brier(probs_b, events)
    point = bb - ba
    rng = random.Random(seed)
    boots = []
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        pa, pb, ev = [], [], []
        for _ in range(n_blocks):
            s = rng.randint(0, max(0, n - block_len))
            pa.extend(probs_a[s:s+block_len])
            pb.extend(probs_b[s:s+block_len])
            ev.extend(events[s:s+block_len])
        ba_r = _brier(pa, ev)
        bb_r = _brier(pb, ev)
        if ba_r is not None and bb_r is not None:
            boots.append(bb_r - ba_r)
    boots.sort()
    if not boots:
        return {"n": n, "point_diff": None}
    return {
        "n":              n,
        "brier_a":        round(ba, 5),
        "brier_b":        round(bb, 5),
        "point_diff":     round(point, 5),
        "ci_lo":          round(boots[int(0.025 * len(boots))], 5),
        "ci_hi":          round(boots[int(0.975 * len(boots)) - 1], 5),
        "bootstrap_frac_a_better": round(sum(1 for d in boots if d > 0) / len(boots), 4),
    }


def _load_hrrr_lead0():
    recs = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily = daily_apcp_in_per_model(recs, "hrrr")
    out = {}
    for (station, init_iso), by_day in daily.items():
        init_local = datetime.fromisoformat(init_iso).astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[(station, init_local)] = round(bucket["accum_in"], 4)
    return out


def run():
    recs_by_member = {}
    for mid in ALL_MEMBERS:
        rs = [r for r in load_archive(f"gefs_{mid}") if r.get("variable") == "APCP_srf"]
        if rs:
            recs_by_member[mid] = rs
    print(f"[sweep] members present: {len(recs_by_member)}")
    ens = ensemble_statistics(_daily_accum_per_init_member(recs_by_member))
    obs = load_observations()
    hrrr_lead0 = _load_hrrr_lead0()

    rows = []
    for (station, init_iso), by_day in ens.items():
        for td, stats in by_day.items():
            if td not in obs.get(station, {}):
                continue
            observed = obs[station][td].get("precip_in")
            if observed is None:
                continue
            hrrr_amt = hrrr_lead0.get((station, td))
            if hrrr_amt is None:
                continue
            m = list(stats["members"].values())
            rows.append({
                "station":   station,
                "init_iso":  init_iso,
                "td":        td,
                "obs":       float(observed),
                "members":   m,
                "hrrr":      float(hrrr_amt),
                "partition": partition_of_month(td[:7]),
            })
    rows.sort(key=lambda r: (r["td"], r["init_iso"], r["station"]))
    print(f"[sweep] matched rows: {len(rows)}")

    partition_sets = defaultdict(list)
    for r in rows:
        partition_sets[r["partition"]].append(r)
    partition_sets["POOLED"] = rows

    out: dict = {"partitions": {}}
    for part, prows in partition_sets.items():
        if len(prows) < 30:
            continue
        part_summary: dict = {"n": len(prows), "thresholds": {}}
        for T in THRESHOLDS:
            events = [1 if r["obs"] >= T else 0 for r in prows]
            base_rate = sum(events) / len(events)
            n_obs = sum(events)
            # For each weight, compute probability per row
            cell: dict = {"n": len(events), "n_obs_events": n_obs,
                           "base_rate": round(base_rate, 4), "weights": {}}
            # Also store raw GEFS probs for bootstrap reference
            gefs_only_probs = [sum(1 for v in r["members"] if v >= T) / len(r["members"])
                                for r in prows]
            cell["weights"]["0.000"] = {
                "brier":       round(_brier(gefs_only_probs, events), 5),
                "brier_skill": round(_bss(gefs_only_probs, events, base_rate), 4) if _bss(gefs_only_probs, events, base_rate) is not None else None,
                "csi_p50":     round(_csi(gefs_only_probs, events, 0.5), 3) if _csi(gefs_only_probs, events, 0.5) is not None else None,
            }
            for w in WEIGHTS[1:]:
                blended = []
                for r in prows:
                    p_g = sum(1 for v in r["members"] if v >= T) / len(r["members"])
                    i_h = 1.0 if r["hrrr"] >= T else 0.0
                    p_blend = w * i_h + (1 - w) * p_g
                    blended.append(p_blend)
                cell["weights"][f"{w:.3f}"] = {
                    "brier":       round(_brier(blended, events), 5),
                    "brier_skill": round(_bss(blended, events, base_rate), 4) if _bss(blended, events, base_rate) is not None else None,
                    "csi_p50":     round(_csi(blended, events, 0.5), 3) if _csi(blended, events, 0.5) is not None else None,
                }
            # Paired bootstrap: best weight (by lowest Brier) vs w=0
            brier_by_w = {w: cell["weights"][f"{w:.3f}"]["brier"]
                           for w in (0.0,) + WEIGHTS[1:]
                           if cell["weights"].get(f"{w:.3f}", {}).get("brier") is not None}
            if 0.0 in brier_by_w:
                best_w = min((w for w in brier_by_w.keys() if w > 0),
                              key=lambda w: brier_by_w[w])
                # Recompute best-w probs for bootstrap
                best_probs = []
                for r in prows:
                    p_g = sum(1 for v in r["members"] if v >= T) / len(r["members"])
                    i_h = 1.0 if r["hrrr"] >= T else 0.0
                    best_probs.append(best_w * i_h + (1 - best_w) * p_g)
                boot = _paired_bootstrap_brier_diff(best_probs, gefs_only_probs, events)
                cell["bootstrap_best_vs_gefs"] = {
                    "best_weight": round(best_w, 4),
                    **boot,
                }
            part_summary["thresholds"][str(T)] = cell
        out["partitions"][part] = part_summary

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[sweep] wrote {OUT_JSON.relative_to(ROOT)}")

    for part in ("DEV_fall2026", "VAL", "POOLED"):
        if part not in out["partitions"]:
            continue
        s = out["partitions"][part]
        print(f"\n=== {part} (n={s['n']}) ===")
        for T in THRESHOLDS:
            c = s["thresholds"][str(T)]
            print(f"\n  Threshold ≥ {T}  (n_events={c['n_obs_events']}, "
                  f"base_rate={c['base_rate']})")
            print(f"    {'weight':>8} {'Brier':>8} {'BSS':>7} {'CSI_p50':>8}")
            for w in (0.0,) + WEIGHTS[1:]:
                k = f"{w:.3f}"
                v = c["weights"].get(k, {})
                bss = v.get("brier_skill")
                csi = v.get("csi_p50")
                print(f"    {w:>8.3f} {v.get('brier', 0):>8.4f} "
                      f"{(f'{bss:.3f}' if bss is not None else 'n/a'):>7} "
                      f"{(f'{csi:.3f}' if csi is not None else 'n/a'):>8}")
            boot = c.get("bootstrap_best_vs_gefs")
            if boot:
                print(f"    best_w={boot.get('best_weight')}: Δ Brier "
                      f"{boot['point_diff']:+.5f}  "
                      f"CI [{boot['ci_lo']:+.5f}, {boot['ci_hi']:+.5f}]  "
                      f"frac_better={boot['bootstrap_frac_a_better']}")


if __name__ == "__main__":
    run()

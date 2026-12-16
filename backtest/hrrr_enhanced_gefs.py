"""
hrrr_enhanced_gefs.py — add HRRR as a 32nd "member" to the 31-member
GEFS ensemble and verify whether heavy-precipitation probabilities
improve.

Directive (latest turn, #3): "Investigate HRRR-enhanced GEFS ensemble
probabilities. The spring heavy precipitation results suggest that
HRRR may contain valuable extreme-event information that the GEFS
ensemble mean smooths away."

Evidence in favour (PR #123):
  At ≥1.00" heavy threshold on the VAL (spring convective) sample,
  HRRR CSI 0.526 crushed GEFS CSI 0.059. The GEFS ensemble members
  all share GFS-driven boundary conditions and 0.5° resolution —
  they systematically underresolve heavy convective cells.

Experiment: treat HRRR as a 32nd ensemble member and recompute:
  P_HRRR_32m(≥T) = (count GEFS members ≥ T + I(HRRR_point ≥ T)) / 32

Compare to raw GEFS P(≥T) and to HRRR point-prediction indicator.

Metrics per threshold T ∈ {0.10, 0.25, 0.50, 1.00}:
  - Brier score
  - Reliability at four bins
  - CSI (treating P ≥ 0.5 as "forecast event")
  - Brier skill vs climatology

Expected story: at T = 1.00" where HRRR beats GEFS alone, adding it
as a 32nd member should IMPROVE probability skill. At T = 0.10"
where GEFS already dominates, adding HRRR shouldn't hurt much.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from backtest.archive_loader import load_archive, load_observations
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import brier
from backtest.data_partitions import partition_of_month

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "hrrr_enhanced_gefs_summary.json"

ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)


def _load_hrrr_lead0() -> dict[tuple, float]:
    """{(station, target_date_iso): hrrr_lead0_in}"""
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("America/Indiana/Indianapolis")
    recs = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily = daily_apcp_in_per_model(recs, "hrrr")
    out: dict[tuple, float] = {}
    for (station, init_iso), by_day in daily.items():
        init_local = datetime.fromisoformat(init_iso).astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[(station, init_local)] = round(bucket["accum_in"], 4)
    return out


def _brier_skill(probs: list[float], obs_events: list[int],
                   base_rate: float) -> float | None:
    """Brier skill score vs climatology-base-rate forecast."""
    n = len(probs)
    if n == 0:
        return None
    bs = sum((p - e) ** 2 for p, e in zip(probs, obs_events)) / n
    bs_clim = sum((base_rate - e) ** 2 for e in obs_events) / n
    return 1.0 - bs / bs_clim if bs_clim > 0 else None


def _csi_at_pct(probs: list[float], obs_events: list[int],
                 pct: float = 0.5) -> dict:
    tp = fp = fn = tn = 0
    for p, e in zip(probs, obs_events):
        f_e = p >= pct
        o_e = e == 1
        if f_e and o_e: tp += 1
        elif f_e and not o_e: fp += 1
        elif not f_e and o_e: fn += 1
        else: tn += 1
    denom = tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
             "csi": tp / denom if denom else None}


def run():
    # Build per-member daily accumulations
    recs_by_member = {}
    for mid in ALL_MEMBERS:
        rs = [r for r in load_archive(f"gefs_{mid}") if r.get("variable") == "APCP_srf"]
        if rs:
            recs_by_member[mid] = rs
    present = sorted(recs_by_member.keys())
    print(f"[hrrr_enhanced_gefs] GEFS members available: {len(present)}")

    ens = ensemble_statistics(_daily_accum_per_init_member(recs_by_member))
    obs = load_observations()
    hrrr_lead0 = _load_hrrr_lead0()

    # Build rows: one per (station, init, target_date) where all pieces are present
    rows: list[dict] = []
    for (station, init_iso), by_day in ens.items():
        for td, stats in by_day.items():
            if td not in obs.get(station, {}):
                continue
            observed = obs[station][td].get("precip_in")
            if observed is None:
                continue
            hrrr_amt = hrrr_lead0.get((station, td))
            if hrrr_amt is None:
                continue   # need HRRR for the comparison
            members = list(stats["members"].values())
            rows.append({
                "station":   station,
                "init_iso":  init_iso,
                "td":        td,
                "observed":  float(observed),
                "members":   members,
                "hrrr_amt":  float(hrrr_amt),
                "partition": partition_of_month(td[:7]),
            })
    print(f"[hrrr_enhanced_gefs] {len(rows)} matched rows (GEFS 31 + HRRR + obs)")

    # Base rate per partition
    partition_sets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        partition_sets[r["partition"]].append(r)
    partition_sets["POOLED"] = rows

    out: dict = {"partitions": {}}
    for part, part_rows in partition_sets.items():
        if not part_rows:
            continue
        part_summary: dict = {"n": len(part_rows), "thresholds": {}}
        for T in THRESHOLDS:
            # GEFS alone: P(≥T) = members ≥ T / n_members
            # HRRR-enhanced 32m: (count ≥ T + I(hrrr ≥ T)) / 32
            # HRRR-indicator baseline: I(hrrr ≥ T) ∈ {0, 1}
            p_gefs: list[float] = []
            p_h32m: list[float] = []
            p_hrrr_only: list[float] = []
            obs_events: list[int] = []
            for r in part_rows:
                m = r["members"]
                n_members = len(m)
                count = sum(1 for v in m if v >= T)
                p_g = count / n_members if n_members else 0.0
                p_32 = (count + (1 if r["hrrr_amt"] >= T else 0)) / (n_members + 1)
                p_gefs.append(p_g)
                p_h32m.append(p_32)
                p_hrrr_only.append(1.0 if r["hrrr_amt"] >= T else 0.0)
                obs_events.append(1 if r["observed"] >= T else 0)
            base_rate = sum(obs_events) / len(obs_events) if obs_events else 0.0
            n_obs = sum(obs_events)
            cell = {
                "n":            len(obs_events),
                "n_obs_events": n_obs,
                "base_rate":    round(base_rate, 4),
                "variants": {
                    "gefs_31m": {
                        "brier":       round(brier(p_gefs, obs_events), 4),
                        "brier_skill": (round(_brier_skill(p_gefs, obs_events, base_rate), 4)
                                         if _brier_skill(p_gefs, obs_events, base_rate) is not None else None),
                        "csi_at_pct_50": _csi_at_pct(p_gefs, obs_events, 0.5),
                    },
                    "hrrr_plus_gefs_32m": {
                        "brier":       round(brier(p_h32m, obs_events), 4),
                        "brier_skill": (round(_brier_skill(p_h32m, obs_events, base_rate), 4)
                                         if _brier_skill(p_h32m, obs_events, base_rate) is not None else None),
                        "csi_at_pct_50": _csi_at_pct(p_h32m, obs_events, 0.5),
                    },
                    "hrrr_indicator": {
                        "brier":       round(brier(p_hrrr_only, obs_events), 4),
                        "brier_skill": (round(_brier_skill(p_hrrr_only, obs_events, base_rate), 4)
                                         if _brier_skill(p_hrrr_only, obs_events, base_rate) is not None else None),
                        "csi_at_pct_50": _csi_at_pct(p_hrrr_only, obs_events, 0.5),
                    },
                },
            }
            part_summary["thresholds"][str(T)] = cell
        out["partitions"][part] = part_summary

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[hrrr_enhanced_gefs] wrote {OUT_JSON.relative_to(ROOT)}")

    for part in ("DEV_fall2026", "VAL", "POOLED"):
        if part not in out["partitions"]:
            continue
        s = out["partitions"][part]
        print(f"\n=== {part} (n={s['n']}) ===")
        print(f"{'Thr':>6} {'Nevents':>8} {'GEFS31_BSS':>12} {'HRRR32_BSS':>12} "
              f"{'HRRR_BSS':>10} {'GEFS_CSI':>9} {'HRRR32_CSI':>12} {'HRRR_CSI':>9}")
        for T in THRESHOLDS:
            c = s["thresholds"][str(T)]
            v = c["variants"]
            g_bss = v["gefs_31m"]["brier_skill"]
            h_bss = v["hrrr_plus_gefs_32m"]["brier_skill"]
            hr_bss = v["hrrr_indicator"]["brier_skill"]
            g_csi = v["gefs_31m"]["csi_at_pct_50"]["csi"]
            h_csi = v["hrrr_plus_gefs_32m"]["csi_at_pct_50"]["csi"]
            hr_csi = v["hrrr_indicator"]["csi_at_pct_50"]["csi"]
            def _fmt(x): return f"{x:.3f}" if x is not None else "n/a"
            print(f"{T:>6.2f} {c['n_obs_events']:>8} "
                  f"{_fmt(g_bss):>12} {_fmt(h_bss):>12} {_fmt(hr_bss):>10} "
                  f"{_fmt(g_csi):>9} {_fmt(h_csi):>12} {_fmt(hr_csi):>9}")


if __name__ == "__main__":
    run()

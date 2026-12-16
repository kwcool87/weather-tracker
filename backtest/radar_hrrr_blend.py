"""
radar_hrrr_blend.py — evaluate radar-enhanced HRRR precipitation
forecasts via a lead-dependent convex blend of nowcast + HRRR.

Directive (latest turn, #2): "Implement radar-enhanced HRRR
forecasting. Determine whether combining these products improves
precipitation onset, ending and accumulation accuracy beyond either
individual method."

V4 batch results (PR #125) show:
  - Nowcast: better CSI (0.912) and onset timing (96.3%)
  - HRRR:    tied on MAE accumulation (both ~0.36)
  - Per-horizon MAE slightly favors HRRR at 60/180, nowcast at 120

Blending strategy: at horizon h minutes, use weight w(h) on nowcast
and (1-w(h)) on HRRR. Candidate schedules:

  schedule          w(60)   w(120)   w(180)
  --------          -----   ------   ------
  equal             0.50    0.50     0.50
  linear_decay      1.00    0.50     0.00
  short_only        1.00    0.00     0.00
  nowcast_only      1.00    1.00     1.00  (sanity: should match nowcast)
  hrrr_only         0.00    0.00     0.00  (sanity: should match HRRR)

For each schedule, pool rows across all events and report:
  - MAE, bias
  - CSI @ 0.01" measurable, 0.10", 0.25", 0.50"
  - Per-horizon breakdown

Goal: identify a non-trivial schedule that BEATS BOTH individual
methods on pooled MAE + preserves nowcast's onset timing advantage.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PILOT_LOG = ROOT / "backtest" / "nexrad_pilot_results.jsonl"
OUT_JSON  = ROOT / "backtest" / "radar_hrrr_blend_summary.json"

ALGORITHM = "integrated_v4_obs_lag"

SCHEDULES = {
    "nowcast_only":  {60: 1.00, 120: 1.00, 180: 1.00},
    "hrrr_only":     {60: 0.00, 120: 0.00, 180: 0.00},
    "equal_blend":   {60: 0.50, 120: 0.50, 180: 0.50},
    "linear_decay":  {60: 1.00, 120: 0.50, 180: 0.00},
    "short_heavy":   {60: 0.80, 120: 0.40, 180: 0.20},
    "long_heavy":    {60: 0.20, 120: 0.60, 180: 0.90},   # inverted (sanity)
}

EVENT_THRESHOLDS = (0.01, 0.10, 0.25, 0.50)


def _load_v4_rows() -> list[dict]:
    rows: list[dict] = []
    for line in PILOT_LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("pilot_algorithm") != ALGORITHM:
            continue
        if r.get("forecast_complete") is False:
            continue
        rows.append(r)
    return rows


def _load_iem_hourly(station_id: str) -> dict[datetime, float]:
    p = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly" / f"{station_id}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("valid_utc")
        pi = r.get("precip_in")
        if v and pi is not None:
            try:
                out[datetime.fromisoformat(v)] = float(pi)
            except ValueError:
                pass
    return out


def _gauge_accum_in_window(obs: dict, start: datetime, end: datetime) -> float | None:
    """Return summed p01i in (start, end], or None if any hour is missing."""
    t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    total = 0.0
    while t <= end:
        if t not in obs:
            return None
        total += obs[t]
        t += timedelta(hours=1)
    return total


def _hrrr_integrated_accum_in(sid: str, start: datetime, end: datetime) -> float | None:
    from backtest.nexrad_evaluator import _hrrr_integrated_accum_in as impl
    return impl(sid, start, end)


def _event_csi(pairs: list[tuple[float, float]], thr: float) -> dict:
    tp = fp = fn = tn = 0
    for f, o in pairs:
        f_e = f >= thr
        o_e = o >= thr
        if f_e and o_e: tp += 1
        elif f_e and not o_e: fp += 1
        elif not f_e and o_e: fn += 1
        else: tn += 1
    pod = tp / (tp + fn) if (tp + fn) else None
    far = fp / (tp + fp) if (tp + fp) else None
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
             "n_events": tp + fn,
             "pod": round(pod, 3) if pod is not None else None,
             "far": round(far, 3) if far is not None else None,
             "csi": round(csi, 3) if csi is not None else None}


def _summarise(pairs: list[tuple[float, float]]) -> dict:
    valid = [(f, o) for f, o in pairs if f is not None and o is not None]
    if not valid:
        return {"n": 0}
    mae = sum(abs(f - o) for f, o in valid) / len(valid)
    bias = sum(f - o for f, o in valid) / len(valid)
    out = {
        "n": len(valid),
        "mae_in": round(mae, 4),
        "bias_in": round(bias, 4),
        "event_csi": {str(t): _event_csi(valid, t) for t in EVENT_THRESHOLDS},
    }
    return out


def _paired_calendar_day_bootstrap(
    pairs_a: list[tuple],  # (forecast, observed, target_date)
    pairs_b: list[tuple],
    n_boot: int = 1000, seed: int = 20261216,
) -> dict:
    """Paired CALENDAR-DAY block bootstrap of MAE(b) - MAE(a).
    Supersedes the row-block bootstrap previously used here.

    Each element is (forecast, observed, target_date). Rows with the
    same target_date form a single resample unit (avoiding
    within-day station-correlation issues)."""
    import random
    from collections import defaultdict
    from statistics import mean as _mean
    if not pairs_a or len(pairs_a) != len(pairs_b):
        return {"n_days": 0, "point_diff": None}
    # Validate target_date pairing
    buckets_a = defaultdict(list)
    buckets_b = defaultdict(list)
    for (fa, oa, td), (fb, ob, tdb) in zip(pairs_a, pairs_b):
        if td != tdb or oa != ob:
            return {"error": "pair_mismatch"}
        buckets_a[td].append((fa, oa))
        buckets_b[td].append((fb, ob))
    day_keys = sorted(buckets_a.keys())
    n_days = len(day_keys)
    def _mae(buckets):
        vals = [abs(f - o) for bu in buckets for f, o in bu]
        return _mean(vals) if vals else 0.0
    mae_a = _mae([buckets_a[d] for d in day_keys])
    mae_b = _mae([buckets_b[d] for d in day_keys])
    point = mae_b - mae_a
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sample_days = [day_keys[rng.randint(0, n_days - 1)]
                        for _ in range(n_days)]
        ba = _mae([buckets_a[d] for d in sample_days])
        bb = _mae([buckets_b[d] for d in sample_days])
        boots.append(bb - ba)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {
        "n_rows":                    len(pairs_a),
        "n_days":                    n_days,
        "mae_a":                     round(mae_a, 5),
        "mae_b":                     round(mae_b, 5),
        "point_diff":                round(point, 5),
        "ci_lo":                     round(lo, 5),
        "ci_hi":                     round(hi, 5),
        "ci_excludes_zero":          lo > 0 or hi < 0,
        "bootstrap_frac_a_better":   round(sum(1 for d in boots if d > 0) / len(boots), 4),
    }


def run():
    rows = _load_v4_rows()
    print(f"[blend] loaded {len(rows)} v4 pilot rows")

    obs_cache: dict[str, dict] = {}
    # Pair up every (issuance, station, horizon) with nowcast + HRRR + obs
    enriched: list[dict] = []
    for r in rows:
        sid = r["station_id"]
        h = int(r["horizon_min"])
        if h % 60 != 0:
            continue
        iss = datetime.fromisoformat(r["issuance_utc"])
        end = iss + timedelta(minutes=h)
        if sid not in obs_cache:
            obs_cache[sid] = _load_iem_hourly(sid)
        obs = _gauge_accum_in_window(obs_cache[sid], iss, end)
        if obs is None:
            continue
        hrrr = _hrrr_integrated_accum_in(sid, iss, end)
        if hrrr is None:
            continue
        nc = float(r.get("nowcast_accum_in", 0.0) or 0.0)
        enriched.append({
            "station": sid,
            "horizon": h,
            "issuance_utc": r["issuance_utc"],
            "observed": float(obs),
            "nowcast": nc,
            "hrrr": float(hrrr),
            "persist": float(r.get("persist_accum_in") or 0.0),
        })
    print(f"[blend] {len(enriched)} enriched pairs (nowcast + hrrr + gauge)")

    out: dict = {"n_pairs": len(enriched),
                  "schedules": {},
                  "per_horizon": {}}
    for sched_name, w_by_h in SCHEDULES.items():
        pairs_by_h: dict[int, list] = defaultdict(list)
        pairs_all: list = []
        for e in enriched:
            w = w_by_h.get(e["horizon"], 0.5)
            blended = w * e["nowcast"] + (1 - w) * e["hrrr"]
            pairs_by_h[e["horizon"]].append((blended, e["observed"]))
            pairs_all.append((blended, e["observed"]))
        per_h = {str(h): _summarise(ps) for h, ps in pairs_by_h.items()}
        out["schedules"][sched_name] = {
            "weights":      w_by_h,
            "pooled":       _summarise(pairs_all),
            "per_horizon":  per_h,
        }

    # Per-horizon reference numbers: pure nowcast, pure HRRR, persistence
    # + paired bootstrap of equal_blend vs the STRONGER individual input.
    for h in (60, 120, 180):
        sub = sorted([e for e in enriched if e["horizon"] == h],
                      key=lambda e: (e["issuance_utc"], e["station"]))
        if not sub:
            continue
        nc_pairs = [(e["nowcast"], e["observed"]) for e in sub]
        hr_pairs = [(e["hrrr"], e["observed"]) for e in sub]
        ps_pairs = [(e["persist"], e["observed"]) for e in sub]
        blend_pairs = [(0.5 * e["nowcast"] + 0.5 * e["hrrr"], e["observed"])
                        for e in sub]
        nc_s = _summarise(nc_pairs)
        hr_s = _summarise(hr_pairs)
        ps_s = _summarise(ps_pairs)
        bl_s = _summarise(blend_pairs)
        # Identify stronger individual input (lower MAE) per horizon
        if nc_s["mae_in"] < hr_s["mae_in"]:
            strongest_name = "nowcast"
            strongest_pairs = nc_pairs
            strongest_mae = nc_s["mae_in"]
        else:
            strongest_name = "hrrr"
            strongest_pairs = hr_pairs
            strongest_mae = hr_s["mae_in"]
        rel_gain_vs_strongest = (
            (strongest_mae - bl_s["mae_in"]) / strongest_mae
            if strongest_mae > 0 else None
        )
        # Calendar-day paired bootstrap (framework-correct): each
        # resample unit is one target_date, not one row.
        blend_triples    = [(0.5 * e["nowcast"] + 0.5 * e["hrrr"],
                              e["observed"], e["issuance_utc"][:10]) for e in sub]
        strong_triples   = [(bp[0], bp[1], ts) for bp, ts
                             in zip(strongest_pairs,
                                    [e["issuance_utc"][:10] for e in sub])]
        persist_triples  = [(ps[0], ps[1], ts) for ps, ts
                             in zip(ps_pairs,
                                    [e["issuance_utc"][:10] for e in sub])]
        boot_vs_strongest = _paired_calendar_day_bootstrap(blend_triples,
                                                             strong_triples)
        boot_vs_persist = _paired_calendar_day_bootstrap(blend_triples,
                                                           persist_triples)
        out["per_horizon"][str(h)] = {
            "n": len(sub),
            "nowcast":      nc_s,
            "hrrr":         hr_s,
            "persist":      ps_s,
            "equal_blend":  bl_s,
            "strongest_individual":           strongest_name,
            "strongest_individual_mae_in":    strongest_mae,
            "relative_gain_vs_strongest":     round(rel_gain_vs_strongest, 4) if rel_gain_vs_strongest is not None else None,
            "bootstrap_blend_vs_strongest":   boot_vs_strongest,
            "bootstrap_blend_vs_persistence": boot_vs_persist,
        }

    # Pooled calendar-day bootstrap over all horizons
    sub_sorted = sorted(enriched,
                         key=lambda e: (e["issuance_utc"], e["station"], e["horizon"]))
    def _trip(mapfn):
        return [(mapfn(e), e["observed"], e["issuance_utc"][:10])
                 for e in sub_sorted]
    blend_t = _trip(lambda e: 0.5 * e["nowcast"] + 0.5 * e["hrrr"])
    nc_t    = _trip(lambda e: e["nowcast"])
    hr_t    = _trip(lambda e: e["hrrr"])
    ps_t    = _trip(lambda e: e["persist"])
    out["pooled_bootstrap"] = {
        "blend_vs_nowcast":     _paired_calendar_day_bootstrap(blend_t, nc_t),
        "blend_vs_hrrr":        _paired_calendar_day_bootstrap(blend_t, hr_t),
        "blend_vs_persistence": _paired_calendar_day_bootstrap(blend_t, ps_t),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[blend] wrote {OUT_JSON.relative_to(ROOT)}")

    print(f"\n{'='*70}")
    print(f"Pooled across horizons, n = {len(enriched)}")
    print(f"{'='*70}")
    print(f"{'Schedule':<18} {'MAE':>7} {'Bias':>7} {'CSI_0.01':>9} {'CSI_0.10':>9} {'CSI_0.50':>9}")
    print("-" * 65)
    for name, info in out["schedules"].items():
        p = info["pooled"]
        if p.get("n", 0) == 0:
            continue
        csi_01 = p["event_csi"]["0.01"]["csi"]
        csi_10 = p["event_csi"]["0.1"]["csi"]
        csi_50 = p["event_csi"]["0.5"]["csi"]
        print(f"{name:<18} {p['mae_in']:>7.4f} {p['bias_in']:>+7.4f} "
              f"{(csi_01 if csi_01 is not None else 0):>9.3f} "
              f"{(csi_10 if csi_10 is not None else 0):>9.3f} "
              f"{(csi_50 if csi_50 is not None else 0):>9.3f}")

    print(f"\nPer-horizon equal_blend vs strongest individual "
          f"(block-7 bootstrap, 1000 resamples):")
    print(f"{'horizon':>8} {'n':>4} {'strongest':>9} {'strongest_MAE':>13} "
          f"{'blend_MAE':>10} {'gain':>7} {'95% CI (Δ)':>22} {'excl_0':>7}")
    for h in (60, 120, 180):
        ref = out["per_horizon"].get(str(h))
        if ref is None: continue
        b = ref["bootstrap_blend_vs_strongest"]
        print(f"{h:>5}min  {ref['n']:>4} {ref['strongest_individual']:>9} "
              f"{ref['strongest_individual_mae_in']:>13.4f} "
              f"{ref['equal_blend']['mae_in']:>10.4f} "
              f"{ref['relative_gain_vs_strongest']*100:>6.1f}% "
              f"[{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] "
              f"{'YES' if b.get('ci_excludes_zero') else 'no':>7}")

    print(f"\nPooled paired bootstrap:")
    for name, b in out["pooled_bootstrap"].items():
        print(f"  {name}: Δ={b['point_diff']:+.4f} "
              f"95% CI [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}] "
              f"excl 0: {'YES' if b.get('ci_excludes_zero') else 'no'}")


if __name__ == "__main__":
    run()

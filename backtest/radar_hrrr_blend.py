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
    for h in (60, 120, 180):
        sub = [e for e in enriched if e["horizon"] == h]
        out["per_horizon"][str(h)] = {
            "n": len(sub),
            "nowcast":      _summarise([(e["nowcast"], e["observed"]) for e in sub]),
            "hrrr":         _summarise([(e["hrrr"], e["observed"]) for e in sub]),
            "persist":      _summarise([(e["persist"], e["observed"]) for e in sub]),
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

    print(f"\nPer-horizon reference:")
    for h in (60, 120, 180):
        ref = out["per_horizon"][str(h)]
        print(f"  {h:3}min (n={ref['n']}): "
              f"nowcast MAE {ref['nowcast'].get('mae_in', 'n/a')}, "
              f"hrrr {ref['hrrr'].get('mae_in', 'n/a')}, "
              f"persist {ref['persist'].get('mae_in', 'n/a')}")


if __name__ == "__main__":
    run()

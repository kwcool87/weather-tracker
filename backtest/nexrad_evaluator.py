"""
nexrad_evaluator.py — score nexrad_pilot_results.jsonl against IEM
gauge truth, head-to-head nowcast vs persistence per station/horizon.

Directive #4: "Compare against persistence and HRRR at short lead
times. Subsequently investigate blending radar extrapolation with
HRRR and ensemble guidance."

Approach:
  1. Read backtest/nexrad_pilot_results.jsonl — each ok row carries
     (issuance_utc, station_id, horizon_min, nowcast_accum_in,
     persist_accum_in).
  2. For each row, compute the accumulated IEM gauge precip in the
     window (issuance, issuance + horizon_min minutes]. ASOS reports
     hourly (p01i at the top of the hour representing the preceding
     hour); we sum the hour-ending observations in the window.
  3. Report per-station per-horizon:
       - MAE nowcast vs truth
       - MAE persistence vs truth
       - bias
       - event CSI at 0.01" accumulation
  4. Aggregate pooled numbers.

This is the first comparative numbers for radar nowcasting vs
persistence. Zero-result issuance rows (no precip in the region)
yield zero-vs-zero pairs that inflate the N but don't bias CSI.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "nexrad_pilot_results.jsonl"
IEM_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
OUT_JSON = ROOT / "backtest" / "nexrad_evaluation.json"

HORIZON_MINUTES = (30, 60, 120, 180)
EVENT_THRESHOLD_IN = 0.01   # "measurable" event


def _load_iem_hourly(station_id: str) -> dict[datetime, float]:
    """{utc_hour_end: precip_in} — p01i represents hour ENDING at valid_utc."""
    p = IEM_DIR / f"{station_id}.jsonl"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = r.get("valid_utc")
        if v is None:
            continue
        try:
            t = datetime.fromisoformat(v)
        except ValueError:
            continue
        pi = r.get("precip_in")
        if pi is None:
            continue
        out[t] = float(pi)
    return out


def _gauge_accum_in_window(obs_by_hour: dict[datetime, float],
                             start: datetime, end: datetime) -> float | None:
    """Sum hourly ASOS p01i whose hour-end falls in (start, end].
    Returns None if ANY expected hour is missing (so partial-coverage
    pairs don't silently compare to under-counted truth)."""
    t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    total = 0.0
    while t <= end:
        if t not in obs_by_hour:
            return None
        total += obs_by_hour[t]
        t += timedelta(hours=1)
    return total


ALGORITHM_CURRENT = "integrated_v2_cap53dBZ"


def _load_pilot_results(algorithm: str | None = ALGORITHM_CURRENT) -> list[dict]:
    """Load pilot rows. When algorithm is set, filter to only that
    algorithm version — this supersedes earlier (buggy) runs.

    Pre-PR #108 rows carry no `pilot_algorithm` key; those used the
    final-frame-rate × duration formula and are EXCLUDED when
    algorithm=ALGORITHM_CURRENT (the default)."""
    if not RESULTS_LOG.exists():
        return []
    rows = []
    for line in RESULTS_LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        # Skip status rows; keep per-station-horizon data rows
        if "nowcast_accum_in" not in r:
            continue
        if algorithm is not None and r.get("pilot_algorithm") != algorithm:
            continue
        rows.append(r)
    return rows


def _event_scores(pairs: list[tuple[float, float]], thr: float) -> dict:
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
    return {
        "n_events": tp + fn, "n_predicted": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pod": round(pod, 3) if pod is not None else None,
        "far": round(far, 3) if far is not None else None,
        "csi": round(csi, 3) if csi is not None else None,
    }


def _summarise(pairs_nowcast: list[tuple[float, float]],
                pairs_persist: list[tuple[float, float]]) -> dict:
    """Both lists are (forecast_in, observed_in). Compute and compare."""
    if not pairs_nowcast:
        return {"n": 0}
    n = len(pairs_nowcast)
    mae_nc = sum(abs(f - o) for f, o in pairs_nowcast) / n
    mae_ps = sum(abs(f - o) for f, o in pairs_persist) / n
    bias_nc = sum(f - o for f, o in pairs_nowcast) / n
    bias_ps = sum(f - o for f, o in pairs_persist) / n
    return {
        "n":         n,
        "mae_nowcast_in":     round(mae_nc, 4),
        "mae_persistence_in": round(mae_ps, 4),
        "bias_nowcast_in":    round(bias_nc, 4),
        "bias_persistence_in": round(bias_ps, 4),
        "mae_delta_in":       round(mae_nc - mae_ps, 4),
        "nowcast_beats_persist": mae_nc < mae_ps,
        "event_csi_nowcast":     _event_scores(pairs_nowcast,
                                                 EVENT_THRESHOLD_IN),
        "event_csi_persistence": _event_scores(pairs_persist,
                                                 EVENT_THRESHOLD_IN),
    }


def evaluate(algorithm: str | None = ALGORITHM_CURRENT) -> dict:
    rows = _load_pilot_results(algorithm=algorithm)
    if not rows:
        return {
            "error": "no_pilot_rows",
            "algorithm_filter": algorithm,
            "hint": "pre-PR #108 rows (final-frame-rate × duration) "
                    "are excluded. Dispatch the parameterised pilot to "
                    "re-generate under integrated_v2_cap53dBZ.",
        }

    # Cache IEM obs per station
    obs_cache: dict[str, dict] = {}

    # Group pairs by (station_id, horizon_min)
    groups_nc: dict[tuple, list] = defaultdict(list)
    groups_ps: dict[tuple, list] = defaultdict(list)
    n_dropped = 0
    for r in rows:
        sid = r.get("station_id")
        h = r.get("horizon_min")
        iss = r.get("issuance_utc")
        if sid is None or h is None or iss is None:
            n_dropped += 1
            continue
        if sid not in obs_cache:
            obs_cache[sid] = _load_iem_hourly(sid)
        start = datetime.fromisoformat(iss)
        end = start + timedelta(minutes=int(h))
        # Only aligned 60/120/180-min windows: gauge data is hourly,
        # a 30-min horizon can only be scored as 0/60min.
        if int(h) % 60 != 0:
            n_dropped += 1
            continue
        obs = _gauge_accum_in_window(obs_cache[sid], start, end)
        if obs is None:
            n_dropped += 1
            continue
        nc_in = r.get("nowcast_accum_in", 0.0) or 0.0
        ps_in = r.get("persist_accum_in", 0.0) or 0.0
        groups_nc[(sid, int(h))].append((float(nc_in), float(obs)))
        groups_ps[(sid, int(h))].append((float(ps_in), float(obs)))

    # Summarise per (station, horizon) and pooled
    per_cell: dict[str, dict] = {}
    for key in sorted(groups_nc.keys()):
        sid, h = key
        label = f"{sid}_{h}min"
        per_cell[label] = _summarise(groups_nc[key], groups_ps[key])

    # Pooled across stations per horizon
    per_horizon: dict[int, dict] = {}
    for h in HORIZON_MINUTES:
        nc_pool, ps_pool = [], []
        for (sid, hh), pairs in groups_nc.items():
            if hh == h:
                nc_pool.extend(pairs)
                ps_pool.extend(groups_ps[(sid, hh)])
        per_horizon[h] = _summarise(nc_pool, ps_pool)

    # Pooled across everything
    nc_all, ps_all = [], []
    for k, pairs in groups_nc.items():
        nc_all.extend(pairs)
        ps_all.extend(groups_ps[k])
    pooled_all = _summarise(nc_all, ps_all)

    return {
        "n_pilot_rows_in_log": len(rows),
        "n_pairs_scored":      sum(len(v) for v in groups_nc.values()),
        "n_dropped_rows":      n_dropped,
        "per_station_horizon": per_cell,
        "per_horizon":         per_horizon,
        "pooled":              pooled_all,
    }


def main():
    report = evaluate()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"Wrote {OUT_JSON.relative_to(ROOT)}")
    if "error" in report:
        print(f"ERROR: {report['error']}")
        return
    print(f"\n{'='*70}")
    print(f"NEXRAD Nowcast vs Persistence baseline")
    print(f"pilot rows: {report['n_pilot_rows_in_log']}, "
          f"pairs scored: {report['n_pairs_scored']}, "
          f"dropped: {report['n_dropped_rows']}")
    print(f"{'='*70}\n")
    print(f"{'horizon':<10} {'N':>4} {'MAE_nc':>9} {'MAE_ps':>9} "
          f"{'Δ':>8} {'beats?':>8}")
    print("-" * 56)
    for h in HORIZON_MINUTES:
        s = report["per_horizon"][h]
        if s.get("n", 0) == 0:
            continue
        print(f"{h:>5}min    {s['n']:>4} "
              f"{s['mae_nowcast_in']:>9.4f} {s['mae_persistence_in']:>9.4f} "
              f"{s['mae_delta_in']:>+8.4f} "
              f"{'YES' if s['nowcast_beats_persist'] else 'no':>8}")
    print()
    p = report["pooled"]
    if p.get("n", 0):
        print(f"POOLED: n={p['n']}, "
              f"MAE_nc={p['mae_nowcast_in']}, MAE_ps={p['mae_persistence_in']}")
        print(f"CSI@0.01in: nowcast {p['event_csi_nowcast']['csi']}, "
              f"persistence {p['event_csi_persistence']['csi']}")


if __name__ == "__main__":
    main()

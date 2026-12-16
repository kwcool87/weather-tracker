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


# ───── HRRR contender ──────────────────────────────────────────────────

HRRR_DIR_ARCHIVE = ROOT / "backtest" / "data" / "hrrr"
MM_TO_IN = 0.0393700787


def _load_hrrr_apcp_cumulative(station_id: str, year_month: str
                                 ) -> dict[tuple[str, int], float]:
    """{(init_iso, fxx): cumulative_mm_since_init} for HRRR APCP_srf
    at the given station over the given year_month."""
    p = HRRR_DIR_ARCHIVE / f"{year_month}.jsonl"
    if not p.exists():
        return {}
    out: dict[tuple[str, int], float] = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("station_id") != station_id:
            continue
        if r.get("variable") != "APCP_srf":
            continue
        init = r.get("init_datetime")
        fxx = r.get("fxx")
        v = r.get("value")
        if init is None or fxx is None or v is None:
            continue
        out[(init, int(fxx))] = float(v)
    return out


def _hrrr_integrated_accum_in(station_id: str, start: datetime,
                                end: datetime) -> float | None:
    """Return the HRRR per-hour precipitation accumulation summed over
    (start, end] using the latest cycle whose init ≤ start whose
    forecast reach covers `end`. Returns None if no suitable cycle is
    in the archive.

    The archive only carries the 06Z cycle for each day in the winter
    2025-26 batch (and other cycles for Oct-Dec 2026), so this looks
    up the init at start.date() at 06Z first, then falls back to the
    prior day's 06Z if needed."""
    year_month = start.strftime("%Y-%m")
    cum = _load_hrrr_apcp_cumulative(station_id, year_month)
    if not cum:
        return None
    # Also pull prior month in case we need to span months
    prev_month = (start.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
    cum_prev = _load_hrrr_apcp_cumulative(station_id, prev_month)
    cum.update(cum_prev)

    # Candidate inits: same day 06Z, then preceding days 06Z going back
    candidate_inits = []
    for days_back in range(0, 3):
        d = start - timedelta(days=days_back)
        iso = d.replace(hour=6, minute=0, second=0, microsecond=0).isoformat()
        candidate_inits.append(iso)

    best_init = None
    best_fxx_cover = None
    for init_iso in candidate_inits:
        init_dt = datetime.fromisoformat(init_iso)
        if init_dt > start:
            continue
        # Check whether fxx values covering (start, end] exist
        required_fxx = []
        t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        while t <= end:
            fxx = int((t - init_dt).total_seconds() / 3600)
            required_fxx.append(fxx)
            t += timedelta(hours=1)
        if all((init_iso, fx) in cum for fx in required_fxx):
            best_init = init_iso
            best_fxx_cover = required_fxx
            break   # latest init that works, since list is most-recent-first

    if best_init is None:
        return None

    init_dt = datetime.fromisoformat(best_init)
    # We need the per-hour increment for each required fxx:
    #   per_hour(fxx) = cum[fxx] - cum[fxx - 1]  if fxx > 0
    # cum[0] by convention is 0 at init time.
    accum_mm = 0.0
    for fx in best_fxx_cover:
        this_c = cum[(best_init, fx)]
        prev_c = cum.get((best_init, fx - 1), 0.0) if fx > 1 else 0.0
        delta = this_c - prev_c
        if delta < 0:   # rollover / bad decode — skip
            delta = 0.0
        accum_mm += delta
    return round(accum_mm * MM_TO_IN, 4)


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


ALGORITHM_CURRENT = "integrated_v3_completeness"
# Algorithms we accept for scoring (most-recent first). Earlier
# algorithms shipped correctness bugs now documented; they are kept in
# the pilot log for audit but excluded from active evaluation.
ACCEPTED_ALGORITHMS = (ALGORITHM_CURRENT,)


def _load_pilot_results(algorithm: str | None = ALGORITHM_CURRENT,
                         require_complete_forecast: bool = True) -> list[dict]:
    """Load pilot rows. When algorithm is set, filter to only that
    algorithm version — this supersedes earlier (buggy) runs.

    When require_complete_forecast is True (the default), rows with
    forecast_complete == False (nowcast had <80% valid-coverage steps)
    are EXCLUDED — this is directive #3's requirement that incomplete
    forecast periods not be compared against complete observed periods.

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
        if require_complete_forecast and r.get("forecast_complete") is False:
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


ONSET_THRESHOLD_IN = 0.01


def _onset_bucket(forecast_by_horizon: dict[int, float],
                    threshold_in: float = ONSET_THRESHOLD_IN) -> str | None:
    """From {horizon_min: accum_in_up_to_horizon}, return the earliest
    horizon bucket when the running accum crosses threshold.
    Returns "0-60", "60-120", "120-180", or "beyond_180" / None."""
    if not forecast_by_horizon:
        return None
    sorted_h = sorted(forecast_by_horizon.keys())
    prev = 0.0
    for h in sorted_h:
        now = forecast_by_horizon[h]
        if prev < threshold_in and now >= threshold_in:
            bucket_start = sorted_h[sorted_h.index(h) - 1] if sorted_h.index(h) > 0 else 0
            return f"{bucket_start}-{h}"
        prev = now
    # Never crossed threshold
    if max(forecast_by_horizon.values()) < threshold_in:
        return "no_onset"
    return "beyond_last_horizon"


def _observed_onset_bucket(obs_by_hour: dict[datetime, float],
                             start: datetime,
                             max_horizon_min: int = 180,
                             threshold_in: float = ONSET_THRESHOLD_IN) -> str | None:
    """Find which (0, 60], (60, 120], (120, 180] bucket the gauge first
    exceeded threshold IN SUM up to that hour."""
    cum = 0.0
    prev_cum = 0.0
    t = start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    hour_idx = 0
    while (t - start).total_seconds() / 60 <= max_horizon_min:
        hour_idx += 1
        if t not in obs_by_hour:
            return None   # gauge data missing in window
        cum += obs_by_hour[t]
        if prev_cum < threshold_in and cum >= threshold_in:
            end_min = int((t - start).total_seconds() / 60)
            start_min = end_min - 60
            return f"{start_min}-{end_min}"
        prev_cum = cum
        t += timedelta(hours=1)
    if cum < threshold_in:
        return "no_onset"
    return "beyond_last_horizon"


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

    # Pre-cache HRRR per (station, year_month) — read once, reuse across
    # all evaluations.
    hrrr_cache: dict[tuple[str, str], dict] = {}
    def _hrrr_cached(sid: str, start: datetime, end: datetime):
        return _hrrr_integrated_accum_in(sid, start, end)

    # Cache IEM obs per station
    obs_cache: dict[str, dict] = {}

    # Group pairs by (station_id, horizon_min). We now carry three
    # forecasters: nowcast, persistence, HRRR. HRRR pairs are only
    # populated where the archive covers the (issuance, horizon).
    groups_nc: dict[tuple, list] = defaultdict(list)
    groups_ps: dict[tuple, list] = defaultdict(list)
    groups_hr: dict[tuple, list] = defaultdict(list)
    n_dropped = 0
    n_hrrr_missing = 0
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
        hr_in = _hrrr_cached(sid, start, end)
        if hr_in is not None:
            groups_hr[(sid, int(h))].append((float(hr_in), float(obs)))
        else:
            n_hrrr_missing += 1

    # Summarise per (station, horizon) — now three-way (nowcast,
    # persistence, HRRR). HRRR_summary may be None when no archive
    # coverage exists at that (sid, horizon).
    per_cell: dict[str, dict] = {}
    for key in sorted(groups_nc.keys()):
        sid, h = key
        label = f"{sid}_{h}min"
        cell = _summarise(groups_nc[key], groups_ps[key])
        hr_pairs = groups_hr.get(key, [])
        if hr_pairs:
            cell["hrrr"] = _hrrr_only_summary(hr_pairs)
        per_cell[label] = cell

    # Pooled per horizon
    per_horizon: dict[int, dict] = {}
    for h in HORIZON_MINUTES:
        nc_pool, ps_pool, hr_pool = [], [], []
        for (sid, hh), pairs in groups_nc.items():
            if hh == h:
                nc_pool.extend(pairs)
                ps_pool.extend(groups_ps[(sid, hh)])
                hr_pool.extend(groups_hr.get((sid, hh), []))
        cell = _summarise(nc_pool, ps_pool)
        if hr_pool:
            cell["hrrr"] = _hrrr_only_summary(hr_pool)
        per_horizon[h] = cell

    # Pooled across everything
    nc_all, ps_all, hr_all = [], [], []
    for k, pairs in groups_nc.items():
        nc_all.extend(pairs)
        ps_all.extend(groups_ps[k])
        hr_all.extend(groups_hr.get(k, []))
    pooled_all = _summarise(nc_all, ps_all)
    if hr_all:
        pooled_all["hrrr"] = _hrrr_only_summary(hr_all)

    # ONSET SCORING (directive #4): group rows by (issuance, station),
    # collect accums per horizon for nowcast/persist/hrrr, compute which
    # time-bucket each contender predicted onset, compare to gauge.
    by_event: dict[tuple[str, str], dict] = defaultdict(dict)
    for r in rows:
        key = (r["issuance_utc"], r["station_id"])
        h = int(r["horizon_min"])
        if h in (60, 120, 180):
            by_event[key][h] = {
                "nowcast_accum_in":  float(r.get("nowcast_accum_in") or 0.0),
                "persist_accum_in":  float(r.get("persist_accum_in") or 0.0),
            }

    onset_counts: dict[str, dict[str, int]] = {
        "nowcast": defaultdict(int),
        "persist": defaultdict(int),
        "hrrr":    defaultdict(int),
        "observed": defaultdict(int),
    }
    onset_match_counts = {"nowcast": 0, "persist": 0, "hrrr": 0, "total": 0}
    for (iss, sid), horizons in by_event.items():
        if set(horizons.keys()) != {60, 120, 180}:
            continue   # need full set
        start = datetime.fromisoformat(iss)
        if sid not in obs_cache:
            obs_cache[sid] = _load_iem_hourly(sid)
        obs_onset = _observed_onset_bucket(obs_cache[sid], start)
        if obs_onset is None:
            continue
        nc_by_h = {h: horizons[h]["nowcast_accum_in"] for h in horizons}
        ps_by_h = {h: horizons[h]["persist_accum_in"] for h in horizons}
        hr_by_h = {}
        for h in (60, 120, 180):
            acc = _hrrr_cached(sid, start, start + timedelta(minutes=h))
            if acc is not None:
                hr_by_h[h] = acc
        onset_counts["observed"][obs_onset] += 1
        nc_onset = _onset_bucket(nc_by_h)
        ps_onset = _onset_bucket(ps_by_h)
        hr_onset = _onset_bucket(hr_by_h) if hr_by_h else None
        if nc_onset is not None:
            onset_counts["nowcast"][nc_onset] += 1
            if nc_onset == obs_onset:
                onset_match_counts["nowcast"] += 1
        if ps_onset is not None:
            onset_counts["persist"][ps_onset] += 1
            if ps_onset == obs_onset:
                onset_match_counts["persist"] += 1
        if hr_onset is not None:
            onset_counts["hrrr"][hr_onset] += 1
            if hr_onset == obs_onset:
                onset_match_counts["hrrr"] += 1
        onset_match_counts["total"] += 1

    return {
        "algorithm":           algorithm,
        "n_pilot_rows_in_log": len(rows),
        "n_pairs_scored":      sum(len(v) for v in groups_nc.values()),
        "n_hrrr_pairs":        sum(len(v) for v in groups_hr.values()),
        "n_hrrr_missing":      n_hrrr_missing,
        "n_dropped_rows":      n_dropped,
        "per_station_horizon": per_cell,
        "per_horizon":         per_horizon,
        "pooled":              pooled_all,
        "onset_scoring": {
            "n_events_scored":   onset_match_counts["total"],
            "exact_match_rate": {
                "nowcast": (onset_match_counts["nowcast"] / onset_match_counts["total"]
                             if onset_match_counts["total"] else None),
                "persist": (onset_match_counts["persist"] / onset_match_counts["total"]
                             if onset_match_counts["total"] else None),
                "hrrr":    (onset_match_counts["hrrr"] / onset_match_counts["total"]
                             if onset_match_counts["total"] else None),
            },
            "bucket_distribution": {
                k: dict(v) for k, v in onset_counts.items()
            },
        },
    }


def _hrrr_only_summary(pairs: list[tuple[float, float]]) -> dict:
    """Score HRRR separately — not a 'beats' flag since it's measured
    on a potentially smaller sample than nowcast/persistence."""
    if not pairs:
        return {"n": 0}
    n = len(pairs)
    mae = sum(abs(f - o) for f, o in pairs) / n
    bias = sum(f - o for f, o in pairs) / n
    return {
        "n": n,
        "mae_in":    round(mae, 4),
        "bias_in":   round(bias, 4),
        "event_csi": _event_scores(pairs, EVENT_THRESHOLD_IN),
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
    print(f"{'horizon':<10} {'N':>4} {'MAE_nc':>8} {'MAE_ps':>8} "
          f"{'MAE_hr':>8} {'N_hr':>5} {'winner':>12}")
    print("-" * 62)
    for h in HORIZON_MINUTES:
        s = report["per_horizon"][h]
        if s.get("n", 0) == 0:
            continue
        hr = s.get("hrrr", {})
        hr_mae = hr.get("mae_in")
        candidates = {"nowcast": s["mae_nowcast_in"],
                       "persist": s["mae_persistence_in"]}
        if hr_mae is not None:
            candidates["hrrr"] = hr_mae
        winner = min(candidates.items(), key=lambda x: x[1])[0]
        print(f"{h:>5}min    {s['n']:>4} "
              f"{s['mae_nowcast_in']:>8.4f} {s['mae_persistence_in']:>8.4f} "
              f"{(f'{hr_mae:.4f}' if hr_mae is not None else 'n/a'):>8} "
              f"{(hr.get('n', 0)):>5} {winner:>12}")
    print()
    p = report["pooled"]
    if p.get("n", 0):
        print(f"POOLED: n={p['n']}  "
              f"MAE_nc={p['mae_nowcast_in']}  MAE_ps={p['mae_persistence_in']}"
              + (f"  MAE_hr={p['hrrr']['mae_in']} (n_hr={p['hrrr']['n']})"
                  if 'hrrr' in p else ""))
        print(f"CSI@0.01in: nowcast {p['event_csi_nowcast']['csi']}, "
              f"persistence {p['event_csi_persistence']['csi']}"
              + (f", hrrr {p['hrrr']['event_csi']['csi']}" if 'hrrr' in p else ""))

    # ONSET SCORING
    os = report.get("onset_scoring", {})
    if os.get("n_events_scored", 0):
        print(f"\nONSET SCORING: {os['n_events_scored']} events scored (3 full horizons + gauge)")
        print(f"{'':10}{'Exact-bucket match rate':>30}")
        em = os["exact_match_rate"]
        for k in ("nowcast", "persist", "hrrr"):
            val = em.get(k)
            if val is None:
                continue
            print(f"  {k:<8}: {val:.3f}")


if __name__ == "__main__":
    main()

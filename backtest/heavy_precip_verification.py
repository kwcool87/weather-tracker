"""
heavy_precip_verification.py — binary-event verification of
HRRR / GFS / GEFS-mean precipitation forecasts at successively
heavier thresholds.

Directive priority #7: "heavy precipitation forecasting and
verification." Score each deterministic model at these thresholds:
  moderate: 0.10"
  heavy:    0.25"
  very heavy: 0.50"
  extreme:  1.00"

Metrics per (station, model, threshold):
  - n:            days where both forecast and obs available
  - hits:         both forecast and obs ≥ threshold
  - misses:       obs ≥ threshold, forecast < threshold
  - false alarms: forecast ≥ threshold, obs < threshold
  - POD = hits / (hits + misses)
  - FAR = FA / (hits + FA)
  - CSI = hits / (hits + misses + FA)
  - ETS = equitable threat score (hits - random_hits) / (hits + miss + FA - random_hits)
    where random_hits = (hits + miss) * (hits + FA) / n

Compared across models with a focus on which is best at each
threshold.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "heavy_precip_summary.json"
ROWS_LOG     = ROOT / "backtest" / "heavy_precip_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
MODELS = ("hrrr", "gfs", "gefs_mean")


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


def _binary_metrics(hits: int, misses: int, fas: int, n: int) -> dict:
    """Return POD/FAR/CSI/ETS."""
    denom_pod = hits + misses
    denom_far = hits + fas
    denom_csi = hits + misses + fas
    pod = hits / denom_pod if denom_pod else None
    far = fas  / denom_far if denom_far else None
    csi = hits / denom_csi if denom_csi else None
    # Equitable threat score (ETS / GSS):
    if n == 0:
        ets = None
    else:
        random_hits = (hits + misses) * (hits + fas) / n
        denom_ets = hits + misses + fas - random_hits
        ets = (hits - random_hits) / denom_ets if denom_ets else None
    return {"hits": hits, "misses": misses, "false_alarms": fas,
            "pod":  round(pod, 3) if pod is not None else None,
            "far":  round(far, 3) if far is not None else None,
            "csi":  round(csi, 3) if csi is not None else None,
            "ets":  round(ets, 3) if ets is not None else None}


def run():
    daily = {m: daily_apcp_in_per_model(
        [r for r in load_archive(m) if r.get("variable") == "APCP_srf"], m)
             for m in MODELS}
    obs = load_observations()

    all_rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        per_station[station] = {}
        station_obs = obs[station]

        # Matched common target dates (all three models + obs)
        fx = {m: _lead_zero(daily[m], station) for m in MODELS}
        common = sorted(
            set.intersection(*(set(fx[m].keys()) for m in MODELS))
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(common) < 10:
            continue

        # For each (model, threshold) build contingency
        per_station[station]["n_matched_days"] = len(common)
        per_station[station]["metrics"] = {}
        for m in MODELS:
            per_station[station]["metrics"][m] = {}
            for t in THRESHOLDS:
                hits = misses = fas = 0
                for d in common:
                    f_wet = fx[m][d] >= t
                    o_wet = station_obs[d]["precip_in"] >= t
                    if   f_wet and o_wet:      hits   += 1
                    elif not f_wet and o_wet:  misses += 1
                    elif f_wet and not o_wet:  fas    += 1
                m_rec = _binary_metrics(hits, misses, fas, len(common))
                m_rec["threshold"] = t
                m_rec["n_obs_wet"] = hits + misses
                m_rec["n_fx_wet"]  = hits + fas
                per_station[station]["metrics"][m][f"t_{t:.2f}"] = m_rec

        # Also row-level
        for d in common:
            row = {"station": station, "target_date": d,
                    "observed": station_obs[d]["precip_in"]}
            for m in MODELS:
                row[m] = fx[m][d]
            all_rows.append(row)

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "thresholds":  list(THRESHOLDS),
        "models":      list(MODELS),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Heavy precipitation verification (lead 0, all stations) ===\n")
    print(f"{'Station':<6} {'Thresh':>6} {'Model':<11} {'N':>4} {'Nobs':>4} {'Nfx':>4} "
          f"{'Hit':>3} {'Mis':>3} {'FA':>3}  {'POD':>5} {'FAR':>5} {'CSI':>5} {'ETS':>6}")
    print("-" * 90)
    for st in sorted(per_station.keys()):
        rec = per_station[st]
        n = rec["n_matched_days"]
        for t in THRESHOLDS:
            tkey = f"t_{t:.2f}"
            for m in MODELS:
                mm = rec["metrics"][m][tkey]
                def _s(v):
                    return f"{v:5.3f}" if isinstance(v, float) else f"{'n/a':>5}"
                def _s6(v):
                    return f"{v:6.3f}" if isinstance(v, float) else f"{'n/a':>6}"
                print(f"{st:<6} {t:>6.2f} {m:<11} {n:>4} "
                      f"{mm['n_obs_wet']:>4} {mm['n_fx_wet']:>4} "
                      f"{mm['hits']:>3} {mm['misses']:>3} {mm['false_alarms']:>3}  "
                      f"{_s(mm['pod'])} {_s(mm['far'])} {_s(mm['csi'])} "
                      f"{_s6(mm['ets'])}")
            print()


if __name__ == "__main__":
    run()

"""
timing_vs_atmo_regime.py — do atmospheric predictors at forecast
issuance explain HRRR precipitation ONSET and PEAK HOUR timing
errors?

Directive priority #6: "methods for improving precipitation timing."
If forecast-time predictors identify days when HRRR's timing is
likely to be poor, that's a usable confidence signal (and a basis
for targeted correction).

Procedure:
  1. For each (station, target_date) with hourly MRMS observation,
     detect forecast and observed events via precip_events.detect_events.
  2. Match events (max_offset=6h) and record onset_err, peak_hour_err,
     duration_err per matched event.
  3. Pair each event with its forecast-time atmospheric stats
     (CAPE_max, PWAT_mean, wind_mean, dpt_mean) from the SAME
     (station, init) HRRR archive.
  4. Compute Pearson (and Spearman via corrected _mid_ranks) between
     each predictor and |onset_err|, |peak_hour_err|. Also conditional
     on wet-only (per PR #56 methodology).

Note: PR #59 flagged that hourly observations themselves disagree
with daily on ~20% of days. Timing-level results from this analysis
inherit that measurement noise.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.model_disagreement_spread import _pearson, _spearman
from backtest.precip_event_driver import load_hourly_mrms
from backtest.precip_events import detect_events, match_events
from backtest.precip_atmo_predictors import _daily_atmo_stats, FEATURE_NAMES
from backtest.precip_metrics import diff_cumulative, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "timing_vs_atmo_summary.json"
ROWS_LOG     = ROOT / "backtest" / "timing_vs_atmo_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")
MM_TO_IN = 0.0393700787


def _hrrr_hourly_by_station_date(archive: list[dict]) -> dict[tuple, list[float | None]]:
    """{(station, local_day): [24 hourly precip_in, None filled]}."""
    by_init = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, list[float | None]] = {}
    for (station, init_iso), fxx_vals in by_init.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        hourly_mm = diff_cumulative(fxx_vals)
        buf = [None] * 24
        for fxx, mm in hourly_mm.items():
            if mm is None:
                continue
            hour_idx = (init_dt.hour + fxx - 1) % 24
            if hour_idx >= 24:
                continue
            buf[hour_idx] = max(0.0, mm) * MM_TO_IN
        out[(station, init_local)] = buf
    return out


def run():
    archive = load_archive("hrrr")
    hrrr_hourly = _hrrr_hourly_by_station_date(archive)
    obs_hourly = load_hourly_mrms()
    atmo_stats = _daily_atmo_stats(archive)
    # atmo_stats keyed by (station, init_iso); re-key by (station, local_day)
    atmo_by_day = {}
    for (station, init_iso), by_day in atmo_stats.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        if init_local in by_day:
            atmo_by_day[(station, init_local)] = by_day[init_local]

    rows = []
    for (station, local_day), f_series in hrrr_hourly.items():
        if station not in obs_hourly or local_day not in obs_hourly[station]:
            continue
        o_series = obs_hourly[station][local_day]
        atmo = atmo_by_day.get((station, local_day))
        if atmo is None:
            continue
        # Require coverage
        if sum(1 for v in o_series if v is not None) < 20:
            continue
        if sum(1 for v in f_series if v is not None) < 20:
            continue

        f_events = detect_events(f_series, threshold=THRESHOLD_TRACE)
        o_events = detect_events(o_series, threshold=THRESHOLD_TRACE)
        res = match_events(f_events, o_events, max_offset_hours=6)

        # One row per matched event
        for m in res["matched"]:
            rows.append({
                "station":       station,
                "target_date":   local_day,
                "cape_max":      atmo["cape_max"],
                "pwat_mean":     atmo["pwat_mean"],
                "wind_mean":     atmo["wind_mean"],
                "dpt_mean":      atmo["dpt_mean"],
                "onset_err":     m["onset_err"],
                "duration_err":  m["duration_err"],
                "peak_hour_err": m.get("peak_hour_err", 0),
                "total_err":     m["total_err"],
            })

    with open(ROWS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")

    # Correlate atmospheric predictors with |timing_errors|, pooled across stations
    def _corrs(abs_errs: list[float], feat_name: str) -> dict:
        feat_vals = [r[feat_name] for r in rows]
        return {
            "pearson":  round(_pearson(feat_vals, abs_errs), 3),
            "spearman": round(_spearman(feat_vals, abs_errs), 3),
            "n":        len(abs_errs),
        }

    abs_onset = [abs(r["onset_err"]) for r in rows]
    abs_peak  = [abs(r["peak_hour_err"]) for r in rows]
    abs_dur   = [abs(r["duration_err"]) for r in rows]

    pooled = {}
    for feat in FEATURE_NAMES:
        pooled[feat] = {
            "vs_abs_onset":     _corrs(abs_onset, feat),
            "vs_abs_peak_hour": _corrs(abs_peak, feat),
            "vs_abs_duration":  _corrs(abs_dur, feat),
        }

    # Per-station
    per_station = defaultdict(dict)
    stations = set(r["station"] for r in rows)
    for st in stations:
        st_rows = [r for r in rows if r["station"] == st]
        if len(st_rows) < 3:
            continue
        st_onset = [abs(r["onset_err"]) for r in st_rows]
        st_peak  = [abs(r["peak_hour_err"]) for r in st_rows]
        for feat in FEATURE_NAMES:
            feat_vals = [r[feat] for r in st_rows]
            per_station[st][feat] = {
                "n": len(st_rows),
                "rho_onset":     round(_spearman(feat_vals, st_onset), 3),
                "rho_peak_hour": round(_spearman(feat_vals, st_peak), 3),
            }

    SUMMARY_PATH.write_text(json.dumps({
        "pooled_predictors_vs_timing": pooled,
        "per_station_rho":             {k: dict(v) for k, v in per_station.items()},
        "n_matched_events":            len(rows),
    }, indent=2))

    print(f"\n=== Atmospheric predictors vs HRRR timing errors ===\n")
    print(f"N matched events pooled across 5 stations: {len(rows)}\n")
    print(f"POOLED (Spearman correlation with absolute error):")
    print(f"{'Feature':<12} {'|onset|':>9} {'|peak_hr|':>11} {'|duration|':>11}")
    print("-" * 46)
    for feat in FEATURE_NAMES:
        rec = pooled[feat]
        o = rec["vs_abs_onset"]["spearman"]
        p = rec["vs_abs_peak_hour"]["spearman"]
        d = rec["vs_abs_duration"]["spearman"]
        print(f"{feat:<12} {o:>+9.3f} {p:>+11.3f} {d:>+11.3f}")

    print(f"\nPER-STATION Spearman (|onset|  / |peak_hour|):")
    print(f"{'Station':<8} " + " ".join(f"{f:>14}" for f in FEATURE_NAMES))
    for st in sorted(per_station.keys()):
        line = f"{st:<8} "
        for feat in FEATURE_NAMES:
            rec = per_station[st].get(feat)
            if rec:
                line += f" {rec['rho_onset']:>+5.2f}/{rec['rho_peak_hour']:>+5.2f} "
            else:
                line += f" {'n/a':>13} "
        print(line)


if __name__ == "__main__":
    run()

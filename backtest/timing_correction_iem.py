"""
timing_correction_iem.py — walk-forward HRRR onset-timing correction
using IEM ASOS gauge truth.

Replaces PR #41's Open-Meteo-based null result with a gauge-truth
evaluation. The IEM-rescored timing from PR #77 showed consistent
late onset bias (+0.59 to +1.38h) at every station — now we test
whether a walk-forward correction can exploit it.

Methodologies evaluated:
  raw:            no correction baseline
  regional_fixed: single pooled mean bias across all stations
  station_specific: per-station walk-forward mean bias
  regime_specific:  per-station per-regime (CAPE/PWAT tercile) bias

Walk-forward discipline: MIN_TRAIN_N=10 training events before
applying correction. Training set is CHRONOLOGICAL prior-events
only. No test-event contamination.

Metrics on test-period:
  n_matched_test, median onset_err, mean |onset_err|, mean signed bias.
  Also reports missed events and false alarms (NOT just matched),
  per directive: "Do not claim improvement based solely on timing
  accuracy of successfully matched events."

Honest comparison: correction improves ONLY if it reduces |onset|
WITHOUT inflating miss rate.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.iem_vs_openmeteo import _load_iem_hourly
from backtest.precip_event_driver_iem import _load_iem_as_daily_series, _forecast_hourly_by_date
from backtest.precip_events import detect_events, match_events
from backtest.precip_metrics import THRESHOLD_TRACE
from backtest.storm_type import _hrrr_daily_atmo_stats

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "backtest" / "timing_correction_iem_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 10
MAX_OFFSET_HOURS = 6


def _shift_earlier(series: list[float | None], shift_h: int) -> list[float | None]:
    if shift_h <= 0:
        return list(series)
    return list(series[shift_h:]) + [None] * shift_h


def _regime_key(atmo: dict) -> str:
    """Bucket atmo rec into one of 4 regimes based on CAPE and PWAT."""
    cape = atmo.get("cape_max", 0.0) or 0.0
    pwat = atmo.get("pwat_max_mm", 0.0) or 0.0
    cape_high = cape > 500
    pwat_high = pwat > 25
    if cape_high and pwat_high:
        return "unstable_moist"
    if cape_high:
        return "unstable_dry"
    if pwat_high:
        return "stable_moist"
    return "stable_dry"


def _event_day_stats(f_series, o_series, threshold=THRESHOLD_TRACE):
    """Return {matched: [...], miss: int, fa: int}."""
    f = detect_events(f_series, threshold=threshold)
    o = detect_events(o_series, threshold=threshold)
    res = match_events(f, o, max_offset_hours=MAX_OFFSET_HOURS)
    return {
        "matched_onset_errs": [m["onset_err"] for m in res["matched"]],
        "miss":  len(res["missed_events"]),
        "fa":    len(res["false_alarms"]),
        "n_matched": len(res["matched"]),
    }


def run():
    archive = load_archive("hrrr")
    atmo_stats = _hrrr_daily_atmo_stats(archive)
    # atmo_by_station[station][local_day] = atmo rec
    atmo_by_station = defaultdict(dict)
    for (station, init_iso), by_day in atmo_stats.items():
        for day, rec in by_day.items():
            if day not in atmo_by_station[station]:
                atmo_by_station[station][day] = rec

    f_hourly = _forecast_hourly_by_date(
        [r for r in archive if r.get("variable") == "APCP_srf"])
    iem_stations = ["IND", "CMH", "DAY", "SPI"]
    iem_hourly = _load_iem_as_daily_series(iem_stations)

    # Build chronological list per station: (date, f_series, o_series, atmo)
    chrono_by_station: dict[str, list[dict]] = defaultdict(list)
    for station in iem_stations:
        obs = iem_hourly.get(station, {})
        fx  = f_hourly.get(station, {})
        for date in sorted(fx.keys() & obs.keys()):
            o = obs[date]
            if sum(1 for v in o if v is not None) < 20:
                continue
            f = [fx[date].get(h) for h in range(24)]
            if sum(1 for v in f if v is not None) < 20:
                continue
            chrono_by_station[station].append({
                "date": date,
                "f_series": f,
                "o_series": o,
                "atmo":    atmo_by_station.get(station, {}).get(date, {}),
            })

    # Pre-compute all raw match stats per (station, date) for reference
    raw_day_stats: dict[tuple, dict] = {}
    for station, rows in chrono_by_station.items():
        for r in rows:
            raw_day_stats[(station, r["date"])] = _event_day_stats(
                r["f_series"], r["o_series"])

    # Pooled training sets for regional_fixed
    # — but we also need walk-forward; so we compute pooled training mean
    # bias across all stations' prior days.
    global_chrono = []
    for station, rows in chrono_by_station.items():
        for r in rows:
            for err in raw_day_stats[(station, r["date"])]["matched_onset_errs"]:
                global_chrono.append({
                    "date": r["date"], "station": station, "err": err,
                })
    global_chrono.sort(key=lambda r: r["date"])

    per_station_results = {}
    for station in iem_stations:
        rows = chrono_by_station.get(station, [])
        if len(rows) < MIN_TRAIN_N:
            continue

        # Per-station running error list (chronological)
        station_errs: list[float] = []
        # Per-station per-regime running errors
        regime_errs: dict[str, list[float]] = defaultdict(list)

        # Metrics per method
        agg = {
            method: {"matched_onset_errs": [], "miss": 0, "fa": 0,
                      "n_matched": 0, "n_test_days": 0}
            for method in ("raw", "regional_fixed", "station_specific",
                            "regime_specific")
        }

        for i, r in enumerate(rows):
            raw_s = raw_day_stats[(station, r["date"])]

            if len(station_errs) < MIN_TRAIN_N:
                # Still training; accumulate raw errors from this day
                station_errs.extend(raw_s["matched_onset_errs"])
                regime = _regime_key(r["atmo"])
                regime_errs[regime].extend(raw_s["matched_onset_errs"])
                continue

            # Apply each method (training = chrono[:i]) and re-run
            # detection on shifted forecast
            # 1. raw — no shift
            agg["raw"]["matched_onset_errs"].extend(raw_s["matched_onset_errs"])
            agg["raw"]["miss"]    += raw_s["miss"]
            agg["raw"]["fa"]      += raw_s["fa"]
            agg["raw"]["n_matched"] += raw_s["n_matched"]
            agg["raw"]["n_test_days"] += 1

            # 2. regional_fixed
            # Pool training errors across ALL stations (chronological < date)
            d = r["date"]
            pooled_train_errs = [c["err"] for c in global_chrono
                                   if c["date"] < d
                                   and c["station"] != station]
            if len(pooled_train_errs) >= MIN_TRAIN_N:
                shift = round(mean(pooled_train_errs))
                shift = max(0, shift)   # only shift if late bias
            else:
                shift = 0
            f_shifted = _shift_earlier(r["f_series"], shift)
            s = _event_day_stats(f_shifted, r["o_series"])
            agg["regional_fixed"]["matched_onset_errs"].extend(s["matched_onset_errs"])
            agg["regional_fixed"]["miss"]   += s["miss"]
            agg["regional_fixed"]["fa"]     += s["fa"]
            agg["regional_fixed"]["n_matched"] += s["n_matched"]
            agg["regional_fixed"]["n_test_days"] += 1

            # 3. station_specific
            shift = round(mean(station_errs)) if station_errs else 0
            shift = max(0, shift)
            f_shifted = _shift_earlier(r["f_series"], shift)
            s = _event_day_stats(f_shifted, r["o_series"])
            agg["station_specific"]["matched_onset_errs"].extend(s["matched_onset_errs"])
            agg["station_specific"]["miss"]   += s["miss"]
            agg["station_specific"]["fa"]     += s["fa"]
            agg["station_specific"]["n_matched"] += s["n_matched"]
            agg["station_specific"]["n_test_days"] += 1

            # 4. regime_specific (fall back to station-specific if the regime
            # bucket has too few training events)
            regime = _regime_key(r["atmo"])
            regime_pool = regime_errs.get(regime, [])
            if len(regime_pool) >= 5:
                shift = round(mean(regime_pool))
            else:
                shift = round(mean(station_errs)) if station_errs else 0
            shift = max(0, shift)
            f_shifted = _shift_earlier(r["f_series"], shift)
            s = _event_day_stats(f_shifted, r["o_series"])
            agg["regime_specific"]["matched_onset_errs"].extend(s["matched_onset_errs"])
            agg["regime_specific"]["miss"]   += s["miss"]
            agg["regime_specific"]["fa"]     += s["fa"]
            agg["regime_specific"]["n_matched"] += s["n_matched"]
            agg["regime_specific"]["n_test_days"] += 1

            # Update training
            station_errs.extend(raw_s["matched_onset_errs"])
            regime_errs[regime].extend(raw_s["matched_onset_errs"])

        # Summarise
        per_station_results[station] = {}
        for method, rec in agg.items():
            errs = rec["matched_onset_errs"]
            per_station_results[station][method] = {
                "n_test_days":     rec["n_test_days"],
                "n_matched":       rec["n_matched"],
                "miss":            rec["miss"],
                "fa":              rec["fa"],
                "median_onset":    round(median(errs), 2) if errs else None,
                "mean_abs_onset":  round(mean(abs(e) for e in errs), 2) if errs else None,
                "mean_signed_onset": round(mean(errs), 2) if errs else None,
            }

    SUMMARY.write_text(json.dumps({
        "min_train_n": MIN_TRAIN_N,
        "stations":    sorted(per_station_results.keys()),
        "methods":     ["raw", "regional_fixed", "station_specific", "regime_specific"],
        "per_station": per_station_results,
    }, indent=2))

    print("\n=== HRRR onset timing correction — walk-forward vs IEM ASOS ===\n")
    print(f"{'Station':<8} {'Method':<18} {'N_match':>7} {'Miss':>4} {'FA':>3} "
          f"{'MedOnset':>9} {'|Onset|':>8} {'OnsetBias':>10}")
    print("-" * 75)
    for st in sorted(per_station_results.keys()):
        for method in ("raw", "regional_fixed", "station_specific", "regime_specific"):
            r = per_station_results[st][method]
            def _f(v, fmt):
                return (fmt % v) if v is not None else f"{'n/a':>8}"
            print(f"{st:<8} {method:<18} {r['n_matched']:>7} {r['miss']:>4} {r['fa']:>3} "
                  f"{_f(r['median_onset'], '%9.2f'):>9} "
                  f"{_f(r['mean_abs_onset'], '%8.2f'):>8} "
                  f"{_f(r['mean_signed_onset'], '%+10.2f'):>10}")
        print()


if __name__ == "__main__":
    run()

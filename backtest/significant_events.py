"""
significant_events.py — extract significant-weather events from the
existing archive for focused forecasting research.

Directive #3: establish a separate historical event-based research
dataset containing heavy rainfall (>=1, >=2, >=3"), isolated
convective storms, organized convective systems, widespread frontal
precipitation, significant snowfall, rain-to-snow transitions,
freezing rain.

In the current Oct-Dec 2026 archive we can identify a subset of
these event types using existing per-station daily data plus
atmospheric predictors:

  heavy_rainfall:    observed daily precip >= 0.5" (6 class thresholds)
  convective:        storm_type_classifier → ISOL_CONVECT or ORG_CONVECT
  frontal:           storm_type_classifier → FRONTAL
  stratiform:        storm_type_classifier → STRATIFORM, precip > 0.05"
  tropical:          storm_type_classifier → TROPICAL (rare in fall)
  winter:            storm_type_classifier → WINTER
  rain_to_snow:      temp profile crosses freezing WITH precipitation
  freezing_rain:     surface T<32°F AND dpt<2°F AND >0.01" precip

Produces backtest/significant_events.jsonl with one record per
(station, date, event_type) and data/significant_events_summary.json
with counts and sample statistics.

For each event we record:
  - station, date, event_type
  - observed_in (daily total)
  - raw model forecasts (HRRR, GFS, GEFS mean)
  - atmospheric state (CAPE, PWAT, wind, dewpoint, temp mean/range)
  - winner_model (which model had the smallest |error| on this event)

This dataset is intended as a focused subset for difficult-case
investigation; continuous datasets remain the authoritative
calibration/validation populations.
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
from backtest.storm_type import _hrrr_daily_atmo_stats, classify_regime

ROOT = Path(__file__).resolve().parent.parent
EVENTS_LOG = ROOT / "backtest" / "significant_events.jsonl"
SUMMARY    = ROOT / "backtest" / "significant_events_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

MODELS = ("hrrr", "gfs", "gefs_mean")


def _lead_zero(daily: dict, station: str) -> dict[str, dict]:
    out = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = {"accum_in": round(bucket["accum_in"], 4),
                            "init_iso": init_iso}
    return out


def _tag_event(observed_in: float, regime: str, atmo: dict) -> list[str]:
    """Return list of event-type tags for a single day."""
    tags = []
    if observed_in >= 3.0:
        tags.append("heavy_rain_ge_3")
    elif observed_in >= 2.0:
        tags.append("heavy_rain_ge_2")
    elif observed_in >= 1.0:
        tags.append("heavy_rain_ge_1")
    elif observed_in >= 0.5:
        tags.append("heavy_rain_ge_05")

    # Regime tags only if there was precipitation
    if observed_in > 0.01:
        if regime == "ISOL_CONVECT":   tags.append("isolated_convective")
        elif regime == "ORG_CONVECT":  tags.append("organized_convective")
        elif regime == "FRONTAL":      tags.append("frontal")
        elif regime == "STRATIFORM":   tags.append("stratiform")
        elif regime == "TROPICAL":     tags.append("tropical")
        elif regime == "WINTER":       tags.append("winter_precip")

    # Freezing rain heuristic
    if (atmo.get("temp_min_f", 100) < 32 and observed_in > 0.01
          and regime != "WINTER"):
        tags.append("possible_freezing_rain")

    # Rain-to-snow transition heuristic
    if (atmo.get("temp_max_f", 0) > 34 and atmo.get("temp_min_f", 100) < 32
          and observed_in > 0.01):
        tags.append("rain_to_snow_transition")

    return tags


def run():
    archive = load_archive("hrrr")
    atmo_by_init = _hrrr_daily_atmo_stats(archive)
    daily = {m: daily_apcp_in_per_model(
        [r for r in load_archive(m) if r.get("variable") == "APCP_srf"], m)
             for m in MODELS}
    obs = load_observations()

    events: list[dict] = []
    station_fx = {m: {} for m in MODELS}
    for station in sorted(obs.keys()):
        for m in MODELS:
            station_fx[m][station] = _lead_zero(daily[m], station)

    # Build per-station atmospheric stats by local-day (merging init cycles)
    atmo_by_day = defaultdict(dict)   # [station][local_day] = rec
    for (station, init_iso), by_day in atmo_by_init.items():
        for day, rec in by_day.items():
            # first-write wins — expected single cycle in current archive
            if day not in atmo_by_day[station]:
                atmo_by_day[station][day] = rec

    for station, station_obs in obs.items():
        for date, o_rec in station_obs.items():
            o_in = o_rec.get("precip_in")
            if o_in is None:
                continue
            atmo = atmo_by_day.get(station, {}).get(date, {})
            regime = atmo.get("regime", "UNKNOWN")
            tags = _tag_event(o_in, regime, atmo)
            if not tags:
                continue
            # Record model forecasts where available
            model_fx = {}
            for m in MODELS:
                fx = station_fx[m].get(station, {}).get(date)
                if fx:
                    model_fx[m] = fx["accum_in"]
            # Determine winner by |error|
            best_model = None
            best_err = None
            for m, v in model_fx.items():
                err = abs(v - o_in)
                if best_err is None or err < best_err:
                    best_err = err
                    best_model = m
            events.append({
                "station":     station,
                "date":        date,
                "observed_in": o_in,
                "regime":      regime,
                "tags":        tags,
                "atmo":        {k: atmo.get(k) for k in
                                 ("cape_max", "pwat_max_mm", "wind_max",
                                   "temp_mean_f", "temp_max_f", "temp_min_f")},
                "models":      model_fx,
                "best_model":  best_model,
                "best_abs_err": round(best_err, 4) if best_err is not None else None,
            })

    with open(EVENTS_LOG, "w") as fp:
        for e in events:
            fp.write(json.dumps(e) + "\n")

    # Summarise counts per tag
    tag_counts = defaultdict(int)
    tag_best_model = defaultdict(lambda: defaultdict(int))
    tag_abs_err = defaultdict(list)
    for e in events:
        for tag in e["tags"]:
            tag_counts[tag] += 1
            if e["best_model"]:
                tag_best_model[tag][e["best_model"]] += 1
            if e["best_abs_err"] is not None:
                tag_abs_err[tag].append(e["best_abs_err"])

    summary = {}
    for tag in sorted(tag_counts.keys()):
        errs = tag_abs_err[tag]
        summary[tag] = {
            "n_events":    tag_counts[tag],
            "best_model_counts": dict(tag_best_model[tag]),
            "median_best_abs_err": round(sorted(errs)[len(errs) // 2], 4) if errs else None,
            "mean_best_abs_err":   round(sum(errs) / len(errs), 4) if errs else None,
        }
    SUMMARY.write_text(json.dumps(summary, indent=2))

    print("\n=== Significant-weather event dataset ===\n")
    print(f"Total tagged events: {len(events)}")
    print()
    print(f"{'Tag':<30} {'N':>5} {'Best-model counts':<40} {'MedianErr':>10}")
    print("-" * 95)
    for tag in sorted(summary.keys()):
        rec = summary[tag]
        bm_s = ", ".join(f"{k}={v}" for k, v in
                           sorted(rec["best_model_counts"].items()))
        err_s = (f"{rec['median_best_abs_err']:10.4f}"
                  if rec["median_best_abs_err"] is not None else f"{'n/a':>10}")
        print(f"{tag:<30} {rec['n_events']:>5} {bm_s:<40} {err_s}")


if __name__ == "__main__":
    run()

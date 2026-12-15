"""
timing_bias_correction.py — walk-forward systematic precipitation-
timing bias correction for HRRR hourly forecasts.

Finding from PR #39: HRRR's event onset shows systematic LATE bias
at DAY (+2.14 h) and FTCY (+1.53 h), with roughly zero bias at CMH,
IND, SPI. If this is stable in walk-forward, shifting the forecast
hourly series EARLIER by the training-mean onset bias should improve
onset timing accuracy without affecting duration or amount.

Procedure (per station, walk-forward):
  1. Collect training (station, target_date) rows with matched events
     and their onset error (forecast - observed, positive = late).
  2. From the first MIN_TRAIN_N days, compute mean onset bias.
  3. For each subsequent day: shift the forecast hourly series
     EARLIER by round(mean_onset_bias) hours. Re-run detect_events +
     match_events on the shifted series.
  4. Score both raw and shifted onset-error distributions.

Variants:
  raw             : no correction (baseline from PR #39)
  shift_global    : apply overall mean onset bias (train = all prior)
  shift_wet_only  : apply mean onset bias from training days where
                    a matched event was detected (ignores non-events)

Expected outcome: corrected series should REDUCE |onset bias| at
DAY and FTCY toward zero. If corrected |mean onset| ≈ raw |mean
onset|, the "systematic bias" is actually noise. Either answer is
useful.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive
from backtest.precip_events import detect_events, match_events, summarise_matches
from backtest.precip_event_driver import load_hourly_mrms
from backtest.precip_metrics import diff_cumulative, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "timing_bias_summary.json"
ROWS_LOG     = ROOT / "backtest" / "timing_bias_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MM_TO_IN = 0.0393700787
MIN_TRAIN_N = 10


def _hrrr_hourly_by_station_date(archive: list[dict]) -> dict[tuple, list[float]]:
    """{(station, local_day): [24 hourly precip_in, None filled]} at lead 0."""
    by_init = defaultdict(dict)
    for r in archive:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, list[float]] = {}
    for (station, init_iso), fxx_vals in by_init.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        hourly_mm = diff_cumulative(fxx_vals)
        # Build 24-slot array keyed by UTC hour of that init's start day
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


def _shift_earlier(hourly: list[float | None], shift_h: int) -> list[float | None]:
    """Shift a 24-slot hourly series earlier by shift_h hours. Pads with None."""
    if shift_h <= 0:
        return list(hourly)
    out = list(hourly[shift_h:]) + [None] * shift_h
    return out


def _onset_errors_for(forecast_hourly, obs_hourly, threshold=THRESHOLD_TRACE):
    """Return list of onset_err_hours for each matched event in the day."""
    f_events = detect_events(forecast_hourly, threshold=threshold)
    o_events = detect_events(obs_hourly, threshold=threshold)
    res = match_events(f_events, o_events, max_offset_hours=6)
    return [m["onset_err"] for m in res.get("matched", [])]


def run():
    archive = load_archive("hrrr")
    forecasts = _hrrr_hourly_by_station_date(archive)
    obs = load_hourly_mrms()

    all_rows: list[dict] = []
    per_station: dict = {}

    for station in sorted(obs.keys()):
        # Chronological list of (date, forecast_hourly, obs_hourly)
        chrono = []
        for date, f_hourly in sorted(forecasts.items()):
            if date[0] != station:
                continue
            o = obs[station].get(date[1])
            if o is None:
                continue
            chrono.append((date[1], f_hourly, o))
        if len(chrono) < MIN_TRAIN_N + 5:
            continue

        raw_onsets = []
        shifted_onsets = []
        rows = []

        for i, (d, f_hourly, o_hourly) in enumerate(chrono):
            # Compute raw onset errors
            raw_errs = _onset_errors_for(f_hourly, o_hourly)

            if i < MIN_TRAIN_N:
                # Still accumulating training set; just record raw
                raw_onsets.extend(raw_errs)
                continue

            # Training mean onset bias from chrono[:i]
            train_errs = []
            for (td, tf, to_) in chrono[:i]:
                train_errs.extend(_onset_errors_for(tf, to_))
            if not train_errs:
                continue

            # Round to integer shift — can't half-hour shift a per-hour series
            mean_bias_h = round(mean(train_errs))
            if mean_bias_h > 0:
                f_shifted = _shift_earlier(f_hourly, mean_bias_h)
                shifted_errs = _onset_errors_for(f_shifted, o_hourly)
            else:
                # No late bias in training — don't shift
                shifted_errs = raw_errs

            raw_onsets.extend(raw_errs)
            shifted_onsets.extend(shifted_errs)

            rows.append({
                "station": station, "target_date": d,
                "n_train": i,
                "mean_bias_train": round(mean_bias_h, 2),
                "n_raw_matched": len(raw_errs),
                "n_shifted_matched": len(shifted_errs),
            })

        all_rows.extend(rows)
        if len(shifted_onsets) < 5:
            continue

        per_station[station] = {
            "n_train_days": MIN_TRAIN_N,
            "n_eval_days":  len(rows),
            "raw_onsets":   {
                "n":          len(raw_onsets),
                "mean":       round(mean(raw_onsets), 2) if raw_onsets else None,
                "median":     round(median(raw_onsets), 2) if raw_onsets else None,
                "mean_abs":   round(mean(abs(e) for e in raw_onsets), 2) if raw_onsets else None,
            },
            "shifted_onsets": {
                "n":          len(shifted_onsets),
                "mean":       round(mean(shifted_onsets), 2) if shifted_onsets else None,
                "median":     round(median(shifted_onsets), 2) if shifted_onsets else None,
                "mean_abs":   round(mean(abs(e) for e in shifted_onsets), 2) if shifted_onsets else None,
            },
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== HRRR onset-timing bias correction (walk-forward) ===\n")
    print(f"{'Station':<8} {'Raw N':>5} {'Raw Mean':>9} {'Raw |e|':>8}  "
          f"{'Shift N':>7} {'Shift Mean':>10} {'Shift |e|':>10}   Improved?")
    print("-" * 85)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        raw = r["raw_onsets"]
        shf = r["shifted_onsets"]
        improved = (shf["mean_abs"] is not None
                    and raw["mean_abs"] is not None
                    and shf["mean_abs"] < raw["mean_abs"])
        mark = "YES" if improved else "NO"
        print(f"{st:<8} {raw['n']:>5} {raw['mean']:>+9.2f} {raw['mean_abs']:>8.2f}  "
              f"{shf['n']:>7} {shf['mean']:>+10.2f} {shf['mean_abs']:>10.2f}   {mark}")


if __name__ == "__main__":
    run()

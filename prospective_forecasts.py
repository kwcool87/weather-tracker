"""
prospective_forecasts.py — issue genuinely prospective precipitation
forecasts whose valid_period starts AFTER issuance_utc.

Directive #1 reforms the operational architecture:
  - Each forecast declares an explicit valid_period [valid_start_utc,
    valid_end_utc] relative to the actual issuance timestamp.
  - Models align by valid_period, NOT by identical init_time.
  - Different models may use different cycles if they cover equivalent
    future periods.

Forecast horizons (per directive):
  next_1h, next_3h, next_6h, next_12h          — short-range
  remaining_today                              — issuance → next ET midnight
  overnight                                    — next ET midnight → next ET 06:00
  tomorrow                                     — next ET midnight → day-after midnight
  day_plus_1 .. day_plus_10                    — future daily periods

For each horizon:
  For each model (HRRR, GFS, GEFS_mean):
    1. Compute the valid_period [start, end] in UTC
    2. Find the latest cycle whose fxx range covers [start, end]
    3. Extract per-hour precip from that cycle
    4. Sum over [start, end] → forecast accumulation

Produces per (station, horizon, variant):
  valid_start_utc, valid_end_utc
  forecast_horizon_hours (end - issuance)
  valid_period_hours     (end - start)
  model_inits: {model_id: init_iso}
  model_cycle_ages_h: {model_id: age_at_issuance_in_hours}
  model_forecast_in: {model_id: amount}
  forecast_in: blended variant amount

Record types: variant_id ∈ {
  prospective_equal_blend,
  prospective_gefs_mean,
  prospective_ensemble_range,
}
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/Indiana/Indianapolis")

# Per-model publication lag in hours (how long after cycle time
# publication is reliably complete)
PUBLICATION_LAG = {"hrrr": 1.0, "gfs": 4.0, "gefs_mean": 7.0}
# Per-model cycle interval
CYCLE_INTERVAL = {"hrrr": 1, "gfs": 6, "gefs_mean": 6}
# Per-model max fxx we fetch (= how far forward the cycle forecasts)
MODEL_MAX_FXX = {"hrrr": 48, "gfs": 72, "gefs_mean": 240}
# Blending uses these three models
BLEND_MODELS = ("hrrr", "gfs", "gefs_mean")


@dataclass
class Horizon:
    name: str
    valid_start: datetime
    valid_end:   datetime

    def hours_future_from(self, t: datetime) -> float:
        return (self.valid_end - t).total_seconds() / 3600

    def period_hours(self) -> float:
        return (self.valid_end - self.valid_start).total_seconds() / 3600


def define_horizons(now_utc: datetime) -> list[Horizon]:
    """Return canonical forecast horizons for issuance at now_utc.

    All short-range starts at now_utc. Daily horizons use ET midnight
    boundaries converted to UTC.
    """
    now_et = now_utc.astimezone(ET)
    # Next ET-midnight after now
    next_midnight_et = (now_et.replace(hour=0, minute=0, second=0, microsecond=0)
                        + timedelta(days=1))
    next_midnight_utc = next_midnight_et.astimezone(timezone.utc)
    horizons = [
        Horizon("next_1h",  now_utc, now_utc + timedelta(hours=1)),
        Horizon("next_3h",  now_utc, now_utc + timedelta(hours=3)),
        Horizon("next_6h",  now_utc, now_utc + timedelta(hours=6)),
        Horizon("next_12h", now_utc, now_utc + timedelta(hours=12)),
    ]
    # remaining_today only if there's at least an hour until midnight
    if (next_midnight_utc - now_utc).total_seconds() >= 3600:
        horizons.append(Horizon("remaining_today", now_utc, next_midnight_utc))
    # overnight = midnight → 6 AM ET
    overnight_end = (next_midnight_et + timedelta(hours=6)).astimezone(timezone.utc)
    horizons.append(Horizon("overnight", next_midnight_utc, overnight_end))
    # tomorrow full day
    tomorrow_start = next_midnight_utc
    tomorrow_end   = (next_midnight_et + timedelta(days=1)).astimezone(timezone.utc)
    horizons.append(Horizon("tomorrow", tomorrow_start, tomorrow_end))
    # day+2..+10 daily
    for i in range(2, 11):
        start = (next_midnight_et + timedelta(days=i - 1)).astimezone(timezone.utc)
        end   = (next_midnight_et + timedelta(days=i)).astimezone(timezone.utc)
        horizons.append(Horizon(f"day_plus_{i}", start, end))
    return horizons


def latest_cycle_covering(model: str, valid_end: datetime, now_utc: datetime) -> datetime | None:
    """Find the latest cycle for a model whose [cycle_time+1h, cycle_time+MAX_FXX]
    fully covers through valid_end. Returns the cycle datetime or None."""
    interval = CYCLE_INTERVAL[model]
    lag = PUBLICATION_LAG[model]
    max_fxx = MODEL_MAX_FXX[model]
    # Latest plausible cycle: age >= publication lag
    latest_plausible = now_utc - timedelta(hours=lag)
    # Floor to nearest cycle hour
    h = latest_plausible.hour - (latest_plausible.hour % interval)
    base = latest_plausible.replace(hour=h, minute=0, second=0, microsecond=0)
    # Walk back until we find a cycle whose forecast horizon covers valid_end
    for i in range(0, 48):
        candidate = base - timedelta(hours=i * interval)
        age_h = (now_utc - candidate).total_seconds() / 3600
        if age_h < lag:
            continue   # not yet published
        if age_h > 48:
            return None   # stale
        cycle_reach = candidate + timedelta(hours=max_fxx)
        if cycle_reach >= valid_end:
            return candidate
    return None


def _init_local_day(cycle_dt: datetime) -> str:
    return cycle_dt.astimezone(ET).strftime("%Y-%m-%d")


def _extract_hourly_series(model: str, cycle_dt: datetime, station: str) -> dict[datetime, float]:
    """
    Read already-acquired model data from backtest/data/{model}/*.jsonl
    and return {valid_utc_hour: precip_in} for all fxx of the given
    cycle/station.

    If the data isn't in the archive yet, callers should trigger an
    acquisition for (cycle_dt day, cycle_hour). This function only
    reads what's local.
    """
    from backtest.archive_loader import load_archive
    from backtest.apcp_semantics import _hrrr_hourly, _gfs_hourly, _gefs_mean_hourly
    MM_TO_IN = 0.0393700787
    DECODERS = {
        "hrrr":      _hrrr_hourly,
        "gfs":       _gfs_hourly,
        "gefs_mean": _gefs_mean_hourly,
    }
    records = [r for r in load_archive(model)
                if r.get("variable") == "APCP_srf"
                and r.get("station_id") == station
                and r.get("init_datetime") == cycle_dt.isoformat()]
    fxx_vals = {r["fxx"]: r["value"] for r in records}
    if not fxx_vals:
        return {}
    hourly_mm = DECODERS[model](fxx_vals)
    out = {}
    for fxx, mm in hourly_mm.items():
        if mm is None:
            continue
        valid = cycle_dt + timedelta(hours=fxx)
        out[valid] = max(0.0, mm) * MM_TO_IN
    return out


def accumulate_over_period(series: dict[datetime, float],
                             start: datetime, end: datetime) -> float:
    """Sum hourly values in series whose valid_time ∈ (start, end]."""
    total = 0.0
    for valid, amt in series.items():
        # Each series value represents the hour ENDING at valid.
        # Include when the hour's end falls within (start, end].
        if start < valid <= end:
            total += amt
    return total


def issue_prospective_forecasts(now_utc: datetime, stations: list[str]) -> list[dict]:
    """
    Produce a list of prospective forecast records for all
    (station, horizon, variant) combinations possible with currently
    archived data. Records with insufficient model coverage return
    with status='incomplete' and NO forecast_in.
    """
    issuance_iso = now_utc.isoformat()
    horizons = define_horizons(now_utc)

    records: list[dict] = []
    for h in horizons:
        for station in stations:
            # For each model, find a cycle that covers h.valid_end
            per_model: dict[str, dict] = {}
            model_amounts: dict[str, float] = {}
            missing_models = []
            for m in BLEND_MODELS:
                cycle = latest_cycle_covering(m, h.valid_end, now_utc)
                if cycle is None:
                    missing_models.append(m)
                    continue
                series = _extract_hourly_series(m, cycle, station)
                if not series:
                    missing_models.append(m)
                    continue
                # Also require the cycle's forecast actually spans the
                # start of the period
                spans_start = any(v > h.valid_start for v in series.keys())
                if not spans_start:
                    missing_models.append(m)
                    continue
                amount = accumulate_over_period(series, h.valid_start, h.valid_end)
                model_amounts[m] = round(amount, 4)
                per_model[m] = {
                    "init_iso":  cycle.isoformat(),
                    "age_hours": round((now_utc - cycle).total_seconds() / 3600, 2),
                    "max_fxx":   MODEL_MAX_FXX[m],
                }

            base = {
                "issuance_utc":          issuance_iso,
                "station_id":            station,
                "horizon_name":          h.name,
                "valid_start_utc":       h.valid_start.isoformat(),
                "valid_end_utc":         h.valid_end.isoformat(),
                "forecast_horizon_hours": round(h.hours_future_from(now_utc), 2),
                "valid_period_hours":    round(h.period_hours(), 2),
                "model_inits":           {m: per_model[m]["init_iso"] for m in per_model},
                "model_cycle_ages_h":    {m: per_model[m]["age_hours"] for m in per_model},
                "model_forecast_in":     model_amounts,
                "missing_models":        missing_models,
                "family":                "independent",
                "experimental":          True,
            }
            if missing_models:
                # Record it, but mark status=incomplete and no blended forecast
                records.append({**base,
                    "variant_id":       "prospective_incomplete",
                    "algorithm_version": "incomplete_v1",
                    "status":           "incomplete",
                    "forecast_in":      None,
                })
                continue

            # All three models have fresh data covering the period
            vals = [model_amounts[m] for m in BLEND_MODELS]
            equal_blend = round(mean(vals), 4)
            gefs_only   = model_amounts["gefs_mean"]
            v_min, v_max = round(min(vals), 4), round(max(vals), 4)

            records.append({**base,
                "variant_id":        "prospective_equal_blend",
                "algorithm_version": "equal_mean_HGE_v1",
                "forecast_in":       equal_blend,
                "status":            "complete",
            })
            records.append({**base,
                "variant_id":        "prospective_gefs_mean",
                "algorithm_version": "gefs_mean_v1",
                "forecast_in":       gefs_only,
                "status":            "complete",
            })
            records.append({**base,
                "variant_id":        "prospective_ensemble_range",
                "algorithm_version": "three_model_minmax_v1",
                "forecast_in":       equal_blend,
                "forecast_min_in":   v_min,
                "forecast_max_in":   v_max,
                "status":            "complete",
            })
    return records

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


def _available_gefs_members() -> list[str]:
    """Return a sorted list of GEFS member names present in backtest/data/."""
    from pathlib import Path
    root = Path(__file__).resolve().parent / "backtest" / "data"
    members = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and p.name.startswith("gefs_") and p.name != "gefs_mean":
            members.append(p.name.replace("gefs_", ""))
    return members


def _member_period_accumulations(cycle_dt: datetime, station: str,
                                   valid_start: datetime, valid_end: datetime
                                   ) -> dict[str, float]:
    """For each available GEFS member, return accumulated inches over
    the valid_period. Members that don't have cycle data for this init
    are omitted.
    """
    from backtest.archive_loader import load_archive
    from backtest.apcp_semantics import _gefs_mean_hourly
    MM_TO_IN = 0.0393700787

    out: dict[str, float] = {}
    for member_id in _available_gefs_members():
        model_name = f"gefs_{member_id}"
        records = [r for r in load_archive(model_name)
                    if r.get("variable") == "APCP_srf"
                    and r.get("station_id") == station
                    and r.get("init_datetime") == cycle_dt.isoformat()]
        if not records:
            continue
        fxx_vals = {r["fxx"]: r["value"] for r in records}
        hourly_mm = _gefs_mean_hourly(fxx_vals)
        # Accumulate over the period
        total = 0.0
        for fxx, mm in hourly_mm.items():
            if mm is None:
                continue
            valid = cycle_dt + timedelta(hours=fxx)
            if valid_start < valid <= valid_end:
                total += mm * MM_TO_IN
        out[member_id] = round(total, 4)
    return out


def _ensemble_probabilities(member_amounts: dict[str, float]) -> dict:
    """From per-member accumulation (inches) compute probability products."""
    if not member_amounts:
        return {}
    vals = sorted(member_amounts.values())
    n = len(vals)
    thresholds = (0.01, 0.10, 0.25, 0.50, 1.00, 2.00)
    p_above = {f"p_above_{t:.2f}".replace(".", "_"):
                round(sum(1 for v in vals if v > t) / n, 3)
                for t in thresholds}
    # Quantiles 10th, 25th, 50th (median), 75th, 90th
    def _q(p: float) -> float:
        idx = max(0, min(n - 1, int(round(p * (n - 1)))))
        return vals[idx]
    quantiles = {
        "q10": round(_q(0.10), 4),
        "q25": round(_q(0.25), 4),
        "q50": round(_q(0.50), 4),
        "q75": round(_q(0.75), 4),
        "q90": round(_q(0.90), 4),
    }
    from statistics import mean as _m
    from statistics import pstdev
    return {
        "n_members":  n,
        "ens_mean":   round(_m(vals), 4),
        "ens_stdev":  round(pstdev(vals), 4),
        "quantiles":  quantiles,
        **p_above,
    }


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


# Which models are REQUIRED vs OPTIONAL per horizon (expressed as
# hours of horizon-reach). HRRR max_fxx=48 so required only up to
# horizons with valid_end <= now + 36h. Beyond that, HRRR is OPTIONAL
# (contributes if present but not required). GEFS is always required
# (max_fxx=240 covers the entire 10-day range). GFS is required up
# to GFS's max_fxx=72h.
MODEL_REQUIRED_WHEN_HORIZON_HOURS_WITHIN = {
    "hrrr":      36,   # require only for ≤36h horizons
    "gfs":       72,   # require up to 72h
    "gefs_mean": 240,  # require everywhere
}

# Native accumulation window per model, in hours. A model MUST NOT
# represent precipitation over a period shorter than its native window
# — doing so would require unjustified intra-window interpolation (the
# most recent directive explicitly bans this). For a horizon whose
# valid_period is shorter than the window, that model is reported as
# missing with reason `coarser_than_horizon`.
MODEL_NATIVE_ACCUMULATION_WINDOW_H = {
    "hrrr":      1,    # cumulative-since-init → true 1h per-hour diffs
    "gfs":       6,    # 6h windowed cumulative
    "gefs_mean": 6,    # 3h for fxx<=240 historically, but 6h shards
                        # populate the primary series; conservative 6h
}


def _is_model_required_for_horizon(model: str, horizon_hours: float) -> bool:
    """True when the model must be present to issue a COMPLETE forecast."""
    return horizon_hours <= MODEL_REQUIRED_WHEN_HORIZON_HOURS_WITHIN[model]


def _is_model_too_coarse_for_period(model: str, valid_period_hours: float
                                      ) -> bool:
    """True when the forecast period is shorter than the model's native
    accumulation window — the model cannot contribute without
    interpolation that the directive forbids."""
    return valid_period_hours < MODEL_NATIVE_ACCUMULATION_WINDOW_H[model]


def issue_prospective_forecasts(now_utc: datetime, stations: list[str]) -> list[dict]:
    """
    Produce prospective forecast records for all (station, horizon,
    variant) combinations. Model requirement depends on horizon:
      - HRRR required only for horizons ≤ 36h (half its 48h max_fxx,
        conservative for publication lag).
      - GFS required for horizons ≤ 72h.
      - GEFS mean required at every horizon (240h max_fxx covers 10
        days).
    When a REQUIRED model is missing, the record is INCOMPLETE and no
    forecast_in is produced. When an OPTIONAL model is missing, the
    record is COMPLETE and the blend uses whichever models are present.
    """
    issuance_iso = now_utc.isoformat()
    horizons = define_horizons(now_utc)

    records: list[dict] = []
    for h in horizons:
        horizon_h = h.hours_future_from(now_utc)
        valid_period_h = h.period_hours()
        for station in stations:
            per_model: dict[str, dict] = {}
            model_amounts: dict[str, float] = {}
            missing_models = []
            missing_reasons: dict[str, str] = {}
            for m in BLEND_MODELS:
                # Directive #1 safeguard: do NOT represent coarse-window
                # models over sub-window horizons via interpolation.
                if _is_model_too_coarse_for_period(m, valid_period_h):
                    missing_models.append(m)
                    missing_reasons[m] = "coarser_than_horizon"
                    continue
                cycle = latest_cycle_covering(m, h.valid_end, now_utc)
                if cycle is None:
                    missing_models.append(m)
                    missing_reasons[m] = "no_covering_cycle"
                    continue
                series = _extract_hourly_series(m, cycle, station)
                if not series:
                    missing_models.append(m)
                    missing_reasons[m] = "no_data_on_disk"
                    continue
                spans_start = any(v > h.valid_start for v in series.keys())
                if not spans_start:
                    missing_models.append(m)
                    missing_reasons[m] = "series_does_not_span_valid_start"
                    continue
                amount = accumulate_over_period(series, h.valid_start, h.valid_end)
                model_amounts[m] = round(amount, 4)
                per_model[m] = {
                    "init_iso":  cycle.isoformat(),
                    "age_hours": round((now_utc - cycle).total_seconds() / 3600, 2),
                    "max_fxx":   MODEL_MAX_FXX[m],
                }

            # Determine if any REQUIRED model is missing.
            # A model classified `coarser_than_horizon` is PHYSICALLY
            # incapable of contributing (its native accumulation window
            # exceeds the horizon's valid_period); calling it "required"
            # would be a false negative — the forecast is NOT missing
            # information it could not have anyway. So such models are
            # excluded from required_missing.
            required_missing = [
                m for m in missing_models
                if _is_model_required_for_horizon(m, horizon_h)
                and missing_reasons.get(m) != "coarser_than_horizon"
            ]
            available_models = sorted(model_amounts.keys())

            base = {
                "issuance_utc":          issuance_iso,
                "station_id":            station,
                "horizon_name":          h.name,
                "valid_start_utc":       h.valid_start.isoformat(),
                "valid_end_utc":         h.valid_end.isoformat(),
                "forecast_horizon_hours": round(horizon_h, 2),
                "valid_period_hours":    round(h.period_hours(), 2),
                "model_inits":           {m: per_model[m]["init_iso"] for m in per_model},
                "model_cycle_ages_h":    {m: per_model[m]["age_hours"] for m in per_model},
                "model_forecast_in":     model_amounts,
                "model_native_window_h": {m: MODEL_NATIVE_ACCUMULATION_WINDOW_H[m]
                                            for m in model_amounts},
                "available_models":      available_models,
                "missing_models":        missing_models,
                "missing_reasons":       missing_reasons,
                "missing_required":      required_missing,
                "family":                "independent",
                "experimental":          True,
            }

            # Compute ensemble probability products from available per-member
            # GEFS cycles whose init is the same cycle used for GEFS mean.
            ensemble_probs = {}
            if "gefs_mean" in per_model:
                gefs_cycle = datetime.fromisoformat(per_model["gefs_mean"]["init_iso"])
                member_amounts = _member_period_accumulations(
                    gefs_cycle, station, h.valid_start, h.valid_end)
                ensemble_probs = _ensemble_probabilities(member_amounts)
            base["ensemble_probs"] = ensemble_probs

            if required_missing or not available_models:
                records.append({**base,
                    "variant_id":        "prospective_incomplete",
                    "algorithm_version": "incomplete_v1",
                    "status":            "incomplete",
                    "forecast_in":       None,
                })
                continue

            # Enough models to issue a forecast — may be 1, 2, or 3
            vals = [model_amounts[m] for m in available_models]
            equal_blend = round(mean(vals), 4)
            v_min, v_max = round(min(vals), 4), round(max(vals), 4)
            gefs_only = model_amounts.get("gefs_mean")

            # equal-blend variant uses available-models mean
            blend_version = f"equal_mean_{'_'.join(m[0].upper() for m in available_models)}_v2"
            records.append({**base,
                "variant_id":        "prospective_equal_blend",
                "algorithm_version": blend_version,
                "forecast_in":       equal_blend,
                "status":            "complete",
            })
            if gefs_only is not None:
                records.append({**base,
                    "variant_id":        "prospective_gefs_mean",
                    "algorithm_version": "gefs_mean_v1",
                    "forecast_in":       gefs_only,
                    "status":            "complete",
                })
            records.append({**base,
                "variant_id":        "prospective_ensemble_range",
                "algorithm_version": f"minmax_{'_'.join(m[0].upper() for m in available_models)}_v2",
                "forecast_in":       equal_blend,
                "forecast_min_in":   v_min,
                "forecast_max_in":   v_max,
                "status":            "complete",
            })
            # Emit a dedicated ensemble-probability variant when members
            # are available — probability products are first-class
            # prospective forecasts per directive #3.
            if ensemble_probs:
                records.append({**base,
                    "variant_id":        "prospective_ensemble_probabilities",
                    "algorithm_version": f"gefs_{ensemble_probs['n_members']}member_v1",
                    "forecast_in":       ensemble_probs["ens_mean"],
                    "ens_median":        ensemble_probs["quantiles"]["q50"],
                    "ens_stdev":         ensemble_probs["ens_stdev"],
                    "quantiles":         ensemble_probs["quantiles"],
                    "p_above_0_01":      ensemble_probs["p_above_0_01"],
                    "p_above_0_10":      ensemble_probs["p_above_0_10"],
                    "p_above_0_25":      ensemble_probs["p_above_0_25"],
                    "p_above_0_50":      ensemble_probs["p_above_0_50"],
                    "p_above_1_00":      ensemble_probs["p_above_1_00"],
                    "p_above_2_00":      ensemble_probs["p_above_2_00"],
                    "n_ensemble_members": ensemble_probs["n_members"],
                    "status":            "complete",
                })
    return records

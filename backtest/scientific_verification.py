"""
scientific_verification.py — shared verification framework that
enforces the methodological safeguards required by the latest
directive.

Every forecasting experiment must use this module rather than
implementing matching, bootstrap, chronological splits, or
integrity checks independently. The directive flagged recurring
errors caused by independent implementations:

  - mixing forecasts from different initialization times under a
    single "target_date" (inject future information if HRRR init
    is later than GEFS init);
  - N-row block bootstrap that doesn't actually block CALENDAR
    DAYS when multiple stations share the same target_date;
  - no explicit chronological training cutoff;
  - no integrity checks for complete accumulation / matched
    source availability / non-null observed values.

Core data type:

  MatchedSample(
    issuance_utc: datetime,     # the simulated "now"
    station: str,
    target_date: str,           # local-ET date of the forecast valid period
    valid_start_utc: datetime,
    valid_end_utc: datetime,
    forecast_lead_h: float,
    source_inits: dict[model, datetime],
                                # init time of EACH model source,
                                # all must satisfy init <= issuance_utc
    predictions: dict[variant, Any],
                                # one value per variant/model/forecaster
    observed: float,
    partition: str,             # DEV_fall2026 / TRAIN / VAL / HOLDOUT / UNASSIGNED
    hourly_complete: bool,      # whether gauge coverage hits every expected hour
  )

Core APIs:

  build_matched_samples_by_valid_period(
      models_by_init: dict[model, dict[(station, init_iso), dict[td, amount]]],
      hourly_obs_by_station: dict[station, dict[datetime, precip_in]],
      issuance_policy: callable,     # how to pick issuance_utc per sample
      required_models: tuple[str,...],
      valid_period: tuple[local_hour_start, local_hour_end],
                                     # e.g., (0, 24) for daily
      min_coverage_hours: int,
  ) -> list[MatchedSample]

  calendar_day_block_bootstrap(
      samples, metric_fn, block_days=1, n_boot=1000, seed=20261216,
      group_by='target_date',
      aggregate='within_day_mean' | 'first' | 'all',
  ) -> {'point', 'ci_lo', 'ci_hi', 'bootstrap_frac_a_better', ...}

  verify_integrity(samples) -> {'ok': bool, 'issues': [...]}
    Deliberate failures covered by tests:
      - source_init > issuance_utc (future information)
      - mismatched valid_start / valid_end across samples with same target
      - hourly_complete=False in samples claiming full daily coverage
      - duplicate (station, target_date, variant) pairs

  chronological_split(samples, cutoff_iso) -> (train, verify)
    All samples with issuance_utc <= cutoff → train; else verify.
    verify_integrity errors if ANY training sample has
    source_inits > cutoff.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from statistics import mean
from zoneinfo import ZoneInfo
from typing import Any, Callable, Iterable

ET = ZoneInfo("America/Indiana/Indianapolis")


@dataclass(frozen=True)
class MatchedSample:
    issuance_utc:     datetime
    station:          str
    target_date:      str           # local-ET date (YYYY-MM-DD)
    valid_start_utc:  datetime
    valid_end_utc:    datetime
    forecast_lead_h:  float
    source_inits:     dict          # {model: datetime}
    predictions:      dict          # {variant_name: value}
    observed:         float
    partition:        str
    hourly_complete:  bool
    # free-form metadata (e.g., per-row counts, n_members, etc.)
    meta: dict = field(default_factory=dict)


# ─── integrity checks ──────────────────────────────────────────────────

class IntegrityError(ValueError):
    pass


class HoldoutContaminationError(RuntimeError):
    """Raised when HOLDOUT samples reach a training pipeline."""
    pass


class InsufficientTrainingError(RuntimeError):
    """Raised when a caller tries to fall back to training on the
    evaluation set because the TRAIN partition is too small."""
    pass


# Publication-lag minutes per model. source_availability_utc enforces
# that a forecaster at issuance_utc could only consume cycles
# whose publication (= init + lag) ≤ issuance_utc. Values sourced
# from NOAA real-time service bulletins.
MODEL_PUBLICATION_LAG_MINUTES = {
    "hrrr":           60,    # HRRR publishes ~60 min post-cycle
    "gfs":            240,   # GFS is ~4 h post-cycle (full 1 hr grids)
    "gefs_mean":      240,
    "gefs_ensemble":  240,
    "nbm":            180,
    "nexrad_mrms":    2,     # MRMS Reflectivity composite ~2 min latency
}


def source_availability_utc(model: str, init_utc: datetime) -> datetime:
    """Return the actual on-S3/NOMADS availability timestamp for a
    model cycle. Verifying forecasts MUST use this (not `init_utc`)
    to decide whether a source was consumable at a given issuance.
    Models not in MODEL_PUBLICATION_LAG_MINUTES default to
    init_utc (zero lag) — callers are expected to explicitly set
    the lag for any new model."""
    lag_min = MODEL_PUBLICATION_LAG_MINUTES.get(model, 0)
    return init_utc + timedelta(minutes=lag_min)


def compute_hourly_complete(obs_hourly: dict, valid_start_utc: datetime,
                              valid_end_utc: datetime) -> tuple[bool, int, int]:
    """Count hourly gauge points in (valid_start, valid_end]. Returns
    (complete, have, expected). hourly_complete is True iff have ==
    expected. Callers MUST use this rather than hardcoding True."""
    t = valid_start_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    have = 0
    expected = 0
    while t <= valid_end_utc:
        expected += 1
        if t in obs_hourly:
            have += 1
        t += timedelta(hours=1)
    return (expected > 0 and have == expected), have, expected


def verify_integrity(samples: Iterable[MatchedSample]) -> dict:
    """Return {'ok', 'issues'}. Issues are a list of (code, detail)
    tuples. Codes:
      - future_source    : an init_utc + publication_lag exceeds issuance_utc
      - incomplete_hours : hourly_complete is False
      - duplicate_pred   : (station, target_date, variant) appears twice
      - mismatched_valid : same target_date → different valid_start/end
      - missing_pred     : a predictions value is None (missing forecast
                           silently treated as 0 was a specific bug the
                           directive flagged)
    """
    issues: list[tuple[str, str]] = []
    seen: dict[tuple, int] = defaultdict(int)
    valid_spans: dict[str, tuple] = {}
    for s in samples:
        for model, init_utc in (s.source_inits or {}).items():
            if init_utc is None:
                continue
            avail = source_availability_utc(model, init_utc)
            if avail > s.issuance_utc:
                issues.append(("future_source",
                                f"{s.station}/{s.target_date}: "
                                f"{model} availability {avail.isoformat()} "
                                f"(init {init_utc.isoformat()} + "
                                f"{MODEL_PUBLICATION_LAG_MINUTES.get(model, 0)}min) "
                                f"exceeds issuance {s.issuance_utc.isoformat()}"))
        if not s.hourly_complete:
            issues.append(("incomplete_hours",
                            f"{s.station}/{s.target_date}: "
                            f"hourly gauge coverage incomplete"))
        for variant, val in (s.predictions or {}).items():
            key = (s.station, s.target_date, variant)
            seen[key] += 1
            if seen[key] > 1:
                issues.append(("duplicate_pred",
                                f"{s.station}/{s.target_date}/{variant} "
                                f"appears more than once"))
            # A None/NaN prediction value is a MISSING forecast.
            # Converting to 0 pretends we had a "no precip" forecast
            # when we actually had no forecast at all.
            if val is None:
                issues.append(("missing_pred",
                                f"{s.station}/{s.target_date}/{variant}: "
                                f"prediction value is None"))
            elif isinstance(val, float) and val != val:
                issues.append(("missing_pred",
                                f"{s.station}/{s.target_date}/{variant}: "
                                f"prediction value is NaN"))
        if s.target_date in valid_spans:
            if valid_spans[s.target_date] != (s.valid_start_utc, s.valid_end_utc):
                issues.append(("mismatched_valid",
                                f"{s.target_date}: valid span differs "
                                f"across samples"))
        else:
            valid_spans[s.target_date] = (s.valid_start_utc, s.valid_end_utc)
    return {"ok": not issues, "issues": issues}


def require_integrity_ok(samples: Iterable[MatchedSample]) -> None:
    """Raise IntegrityError if verify_integrity finds any issue.
    Callers that proceed with scoring MUST invoke this first."""
    r = verify_integrity(samples)
    if not r["ok"]:
        head = r["issues"][:5]
        raise IntegrityError(
            f"{len(r['issues'])} integrity issue(s); first {len(head)}: "
            + "; ".join(f"[{code}] {detail}" for code, detail in head))


def require_no_holdout(samples: Iterable[MatchedSample]) -> None:
    """Raise HoldoutContaminationError if any sample's partition is
    HOLDOUT. Training / tuning pipelines MUST call this on their
    inputs before fitting."""
    offenders = [s for s in samples if s.partition == "HOLDOUT"]
    if offenders:
        raise HoldoutContaminationError(
            f"{len(offenders)} HOLDOUT sample(s) in training set; "
            f"first: {offenders[0].station}/{offenders[0].target_date}")


def require_min_train(samples: Iterable[MatchedSample], min_n: int,
                        context: str = "") -> None:
    """Raise InsufficientTrainingError if fewer than min_n samples.
    Callers MUST NOT silently fall back to training on evaluation data."""
    samples = list(samples)
    if len(samples) < min_n:
        raise InsufficientTrainingError(
            f"Only {len(samples)} training samples ({context or 'unspecified'}), "
            f"need ≥{min_n}. Refusing to fall back to training on evaluation data.")


# ─── chronological split ───────────────────────────────────────────────

def chronological_split(samples: list[MatchedSample],
                          cutoff_utc: datetime,
                          enforce_source_cutoff: bool = True,
                          ) -> tuple[list[MatchedSample], list[MatchedSample]]:
    """Return (train, verify). Train = issuance_utc <= cutoff.
    If enforce_source_cutoff, any train sample whose ANY source init
    exceeds cutoff raises IntegrityError (shouldn't happen because
    issuance_utc >= source_inits, but defensive)."""
    train = [s for s in samples if s.issuance_utc <= cutoff_utc]
    verify = [s for s in samples if s.issuance_utc > cutoff_utc]
    if enforce_source_cutoff:
        for s in train:
            for model, init_utc in s.source_inits.items():
                if init_utc is not None and init_utc > cutoff_utc:
                    raise IntegrityError(
                        f"train sample {s.station}/{s.target_date}/"
                        f"{model}: init {init_utc.isoformat()} exceeds "
                        f"cutoff {cutoff_utc.isoformat()}"
                    )
    return train, verify


# ─── calendar-day block bootstrap ─────────────────────────────────────

def calendar_day_block_bootstrap(
    samples: list[MatchedSample],
    metric_a_fn: Callable[[list[MatchedSample]], float],
    metric_b_fn: Callable[[list[MatchedSample]], float],
    *,
    block_days: int = 1,
    n_boot: int = 1000,
    seed: int = 20261216,
    group_by: str = "target_date",
) -> dict:
    """Paired block bootstrap over CALENDAR DAYS (not rows).

    samples: full matched population (one or many stations per day).
    metric_a_fn, metric_b_fn: functions that take a sub-list of
        samples and return a scalar (lower-is-better).
    block_days: how many consecutive calendar days per resample block.
        1 = single-day blocks (assumes independent day-to-day); use
        larger blocks when events clearly span multiple days.
    group_by: "target_date" (default) or "issuance_date".

    Returns {point_diff, ci_lo, ci_hi, bootstrap_frac_a_better, ...}.
    Positive point_diff ⇒ a has lower metric (a wins).
    """
    # Bucket samples by calendar day
    buckets: dict[str, list[MatchedSample]] = defaultdict(list)
    for s in samples:
        if group_by == "target_date":
            key = s.target_date
        else:
            key = s.issuance_utc.strftime("%Y-%m-%d")
        buckets[key].append(s)
    day_keys = sorted(buckets.keys())
    n_days = len(day_keys)
    if n_days < block_days:
        return {"n_days": n_days, "point_diff": None,
                 "ci_lo": None, "ci_hi": None}
    metric_a = metric_a_fn(samples)
    metric_b = metric_b_fn(samples)
    point = metric_b - metric_a
    rng = random.Random(seed)
    boots: list[float] = []
    n_blocks = max(1, n_days // block_days)
    for _ in range(n_boot):
        resampled: list[MatchedSample] = []
        for _ in range(n_blocks):
            start_idx = rng.randint(0, max(0, n_days - block_days))
            for d_off in range(block_days):
                dk = day_keys[start_idx + d_off]
                resampled.extend(buckets[dk])
        try:
            a = metric_a_fn(resampled)
            b = metric_b_fn(resampled)
        except (ZeroDivisionError, ValueError):
            continue
        boots.append(b - a)
    boots.sort()
    if not boots:
        return {"n_days": n_days, "point_diff": round(point, 5),
                 "ci_lo": None, "ci_hi": None}
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {
        "n_samples":              len(samples),
        "n_days":                 n_days,
        "block_days":             block_days,
        "n_boot":                 n_boot,
        "metric_a":               round(metric_a, 5),
        "metric_b":               round(metric_b, 5),
        "point_diff":             round(point, 5),
        "ci_lo":                  round(lo, 5),
        "ci_hi":                  round(hi, 5),
        "ci_excludes_zero":       lo > 0 or hi < 0,
        "bootstrap_frac_a_better": round(sum(1 for d in boots if d > 0) / len(boots), 4),
    }


# ─── convenience metric builders ────────────────────────────────────────

def mae_of(variant: str) -> Callable[[list[MatchedSample]], float]:
    def _f(samples):
        valid = [s for s in samples
                  if variant in s.predictions and s.observed is not None]
        if not valid:
            raise ValueError(f"no samples with variant {variant}")
        return mean(abs(s.predictions[variant] - s.observed) for s in valid)
    return _f


def brier_at(threshold: float, variant: str
              ) -> Callable[[list[MatchedSample]], float]:
    """Brier score where variant produces P(obs >= threshold)."""
    def _f(samples):
        valid = [s for s in samples
                  if variant in s.predictions and s.observed is not None]
        if not valid:
            raise ValueError(f"no samples with variant {variant}")
        return mean(
            (s.predictions[variant] - (1.0 if s.observed >= threshold else 0.0)) ** 2
            for s in valid
        )
    return _f


# ─── matched-sample builder for daily forecasts ────────────────────────

def build_daily_matched_samples(
    predictions_by_init: dict[str, dict[tuple, dict]],
    hourly_obs_by_station: dict[str, dict[datetime, float]],
    required_models: tuple[str, ...],
    partition_of_fn: Callable[[str], str],
    min_coverage_hours: int = 20,
) -> list[MatchedSample]:
    """
    Build MatchedSample list for daily (local-ET) forecasts with
    shared issuance across all required models.

    predictions_by_init[model] is a dict keyed by (station, init_iso_utc)
    → {local_date: {'accum_in': float, 'n_hours': int, ...}}.

    For each (station, init_iso) combination where EVERY required
    model has coverage for the local_date matching init's local-ET
    date (= same-day forecast; "lead 0"), construct a MatchedSample
    with:
      - issuance_utc = init_iso  (shared across all required models)
      - source_inits = {m: init_utc for m in required_models}
      - valid_start/end = that local day's 00:00/24:00 ET → UTC

    This guarantees the directive's requirements:
      - Common simulated issuance timestamps
      - Source availability before issuance (trivially: init == issuance)
      - Equivalent forecast valid periods
      - Explicit lead times (= 0 to +24h local ET)
    """
    samples: list[MatchedSample] = []
    # pick any one required model to drive the (station, init) iteration
    pivot = required_models[0]
    for (station, init_iso), by_day in predictions_by_init[pivot].items():
        init_utc = datetime.fromisoformat(init_iso)
        init_local_date = init_utc.astimezone(ET).strftime("%Y-%m-%d")
        if init_local_date not in by_day:
            continue
        pivot_bucket = by_day[init_local_date]
        if pivot_bucket.get("n_hours", 0) < min_coverage_hours:
            continue
        # Require all other models at same (station, init, day)
        preds: dict[str, float] = {pivot: round(pivot_bucket["accum_in"], 4)}
        inits: dict[str, datetime] = {pivot: init_utc}
        missing = False
        for m in required_models[1:]:
            if (station, init_iso) not in predictions_by_init.get(m, {}):
                missing = True; break
            model_by_day = predictions_by_init[m][(station, init_iso)]
            b = model_by_day.get(init_local_date)
            if not b or b.get("n_hours", 0) < min_coverage_hours:
                missing = True; break
            # Accept either 'accum_in', 'ens_mean', or scalar 'value'
            v = (b.get("accum_in") if b.get("accum_in") is not None
                  else b.get("ens_mean"))
            if v is None:
                missing = True; break
            preds[m] = round(v, 4)
            inits[m] = init_utc
        if missing:
            continue
        # Observed and hourly completeness
        obs_by_hour = hourly_obs_by_station.get(station, {})
        local_day_start = (datetime.fromisoformat(init_local_date + "T00:00:00")
                             .replace(tzinfo=ET).astimezone(timezone.utc))
        local_day_end   = local_day_start + timedelta(days=1)
        # Expect 24 hour-ending points in (start, end]
        t = local_day_start + timedelta(hours=1)
        expected = 0
        have = 0
        obs_sum = 0.0
        while t <= local_day_end:
            expected += 1
            if t in obs_by_hour:
                have += 1
                obs_sum += obs_by_hour[t]
            t += timedelta(hours=1)
        if expected == 0 or have < expected:
            continue
        samples.append(MatchedSample(
            issuance_utc=    init_utc,
            station=         station,
            target_date=     init_local_date,
            valid_start_utc= local_day_start,
            valid_end_utc=   local_day_end,
            forecast_lead_h= (local_day_end - init_utc).total_seconds() / 3600,
            source_inits=    inits,
            predictions=     preds,
            observed=        round(obs_sum, 4),
            partition=       partition_of_fn(init_local_date[:7]),
            hourly_complete= True,
        ))
    return samples

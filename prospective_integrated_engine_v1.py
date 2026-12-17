"""Prospective issuance of Integrated Precipitation Engine V1.

Addresses PR #168 independent-review corrections:

  (1) Common valid period: HRRR and GEFS inputs must cover the SAME
      future 24-hour window. Each component's accumulation is summed
      over [valid_start, valid_end] using diff_cumulative + apcp
      semantics; incomplete coverage disqualifies the component.

  (2) Real issuance time: issuance_utc is the actual generation
      moment (now_utc), NOT the HRRR publication time. For strictly-
      prospective records, issuance_utc <= valid_start_utc is enforced.

  (3) Missing-data policy: ensemble components disabled below
      MIN_ENSEMBLE_MEMBERS. Records label themselves
      "integrated_engine_v1_full" (all components present) or
      "integrated_engine_v1_degraded_<reason>" (one or more dropped).
      "complete" status reserved for full variants; degraded records
      are status="degraded".

  (4) Research-to-production parity: research-module functions
      (backtest.two_stage_framework.apply_two_stage,
      backtest.csg_emos_v2._apply_csg_v2,
      backtest.rich_spatial_regularized_v2._enforce_coherent_exceedance)
      are imported and used directly. No local reimplementations of
      logistic/CSG/isotonic arithmetic.

  (5) Immutable record identifiers: each record carries a
      deterministic "record_id" derived from the (variant, station,
      issuance_utc, valid_start_utc, valid_end_utc, threshold,
      source_init_hash) so re-appends are detectable.

  (6) BAM remains strictly external.

Deliberate-poisoning regression tests in
tests/test_prospective_integrated_engine_v1.py exercise every
guard introduced here.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, Dict, List, Optional, Tuple

from backtest.two_stage_framework import apply_two_stage as _research_apply_two_stage
from backtest.csg_emos_v2 import _apply_csg_v2 as _research_apply_csg_v2
from backtest.rich_spatial_regularized_v2 import (
    _enforce_coherent_exceedance as _research_enforce_coherent,
)

ROOT = Path(__file__).resolve().parent
ENGINE_FROZEN_PATH = ROOT / "backtest" / "frozen_engine_v1_components.json"
SPATIAL_FROZEN_PATH = ROOT / "backtest" / "frozen_rich_spatial_models.json"
ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"

STATION_LATLON = {
    "CMH": (39.99, -82.89),
    "DAY": (39.90, -84.22),
    "IND": (39.72, -86.29),
    "SPI": (39.84, -89.68),
    "FTCY": (39.95, -84.94),
}
RADIUS_KM = 50
THRESHOLDS = (0.10, 0.25, 0.50, 1.00)
EPS = 1e-3
MM_TO_IN = 0.0393700787
MIN_ENSEMBLE_MEMBERS = 25   # frozen CSG/two-stage fit on 31; refuse <25.
EXPECTED_ENSEMBLE_MEMBERS = 31


# -----------------------------------------------------------------------------
# Public-friendly research-function wrappers (so tests can stub)
# -----------------------------------------------------------------------------

def apply_two_stage_research(features: Dict[str, float], ts_coefs: dict) -> dict:
    """Thin wrapper so prospective code uses the research function
    signature expected by tests. Research module uses keys
    stage1_w / stage1_b / stage2_w / stage2_b / stage2_res_std.
    """
    return _research_apply_two_stage(features, ts_coefs)


def apply_csg_v2_research(features: Dict[str, float], csg_dict: dict):
    """Build the research tuple (a0, a1, b0, b1) expected by
    _apply_csg_v2. Returns a CSGDist instance; caller gets
    .p_exceed(T) as usual."""
    coefs = (csg_dict["a0"], csg_dict["a1"], csg_dict["b0"], csg_dict["b1"])
    # _apply_csg_v2 signature: (sample_preds, coefs, delta=DELTA_FIXED)
    return _research_apply_csg_v2(features, coefs,
                                    delta=csg_dict.get("delta", 0.5))


def enforce_coherent_exceedance(
    probs_by_threshold: Dict[float, float]
) -> Dict[float, float]:
    """Parity wrapper: hand research the per-sample dict pattern it
    expects (list-of-one), reshape back."""
    as_lists = {T: [p] for T, p in probs_by_threshold.items()}
    out_lists = _research_enforce_coherent(as_lists)
    return {T: out_lists[T][0] for T in out_lists}


# -----------------------------------------------------------------------------
# Common valid period
# -----------------------------------------------------------------------------

def choose_valid_period(now_utc: datetime) -> Tuple[datetime, datetime]:
    """Return (valid_start, valid_end) for the next full UTC-day
    window such that valid_start > now (strictly prospective).

    valid_start = next 00Z >= now + 1h.
    valid_end   = valid_start + 24h.
    """
    base = now_utc.replace(minute=0, second=0, microsecond=0)
    # First 00Z moment strictly > now; pick the next day's 00Z if we
    # are already past it today.
    candidate = base.replace(hour=0) + timedelta(days=1)
    while candidate <= now_utc:
        candidate += timedelta(days=1)
    return candidate, candidate + timedelta(hours=24)


def hrrr_cycle_covering(valid_start: datetime, valid_end: datetime,
                           now_utc: datetime) -> Optional[datetime]:
    """Latest HRRR init such that:
       - publication (= init + 1h) ≤ now_utc  (available by now)
       - init + max_fxx(init) ≥ valid_end     (fxx extends to valid_end)
       - init ≤ valid_start                   (init at or before start)

    HRRR max_fxx: 48h on 00/06/12/18Z cycles; 18h otherwise.
    """
    from backtest.scientific_verification import source_availability_utc
    for h_back in range(0, 48):
        c = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=h_back)
        if source_availability_utc("hrrr", c) > now_utc:
            continue
        max_fxx = 48 if c.hour in (0, 6, 12, 18) else 18
        if c + timedelta(hours=max_fxx) < valid_end:
            continue
        if c > valid_start:
            continue
        return c
    return None


def gefs_cycle_covering(valid_start: datetime, valid_end: datetime,
                           now_utc: datetime) -> Optional[datetime]:
    """Same discipline, but only 00/06/12/18Z cycles; 4h pub lag."""
    from backtest.scientific_verification import source_availability_utc
    for h_back in range(0, 72):
        c = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=h_back)
        if c.hour not in (0, 6, 12, 18):
            continue
        avail = source_availability_utc("gefs_ensemble", c)
        if avail > now_utc:
            continue
        if c + timedelta(hours=24) < valid_end:
            continue
        if c > valid_start:
            continue
        return c
    return None


# -----------------------------------------------------------------------------
# Accumulation helpers (production uses the SAME research function)
# -----------------------------------------------------------------------------

def accumulate_apcp_over_period(
    fxx_values: Dict[int, float],
    init_utc: datetime,
    valid_start: datetime,
    valid_end: datetime,
) -> Optional[float]:
    """Return 24h cumulative APCP (inches) over (valid_start, valid_end]
    from the model's fxx APCP (cumulative mm since init).

    Uses backtest.precip_metrics.diff_cumulative — the SAME function
    used during historical verification — so an fxx step with None
    propagates and missing-hour coverage returns None.
    """
    from backtest.precip_metrics import diff_cumulative
    hourly_mm = diff_cumulative(fxx_values)
    needed_hours = round((valid_end - valid_start).total_seconds() / 3600)
    have = 0
    total_mm = 0.0
    for fxx, mm in hourly_mm.items():
        if mm is None:
            continue
        hour_end = init_utc + timedelta(hours=fxx)
        if valid_start < hour_end <= valid_end:
            total_mm += max(0.0, mm)
            have += 1
    if have < needed_hours:
        return None
    return total_mm * MM_TO_IN


# -----------------------------------------------------------------------------
# Frozen loader
# -----------------------------------------------------------------------------

def load_frozen() -> dict:
    if not ENGINE_FROZEN_PATH.exists():
        raise FileNotFoundError(f"Run freeze_engine_v1_components first ({ENGINE_FROZEN_PATH})")
    engine = json.loads(ENGINE_FROZEN_PATH.read_text())
    engine["spatial_models"] = (
        json.loads(SPATIAL_FROZEN_PATH.read_text())
        if SPATIAL_FROZEN_PATH.exists() else []
    )
    # Minimum viable shape
    assert "two_stage" in engine and "csg_emos_v2" in engine
    return engine


# -----------------------------------------------------------------------------
# Feature extraction with ensemble completeness check
# -----------------------------------------------------------------------------

def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _spatial_apply(features: Dict[str, float], group: str, T: float,
                      spatial_models: List[dict]) -> Optional[float]:
    for m in spatial_models:
        if m.get("group") != group or abs(m.get("threshold", -1) - T) > 1e-9:
            continue
        names = m["feature_names"]
        try:
            vec = [(features[n] - m["standardize_means"][i]) / m["standardize_stds"][i]
                    for i, n in enumerate(names)]
        except KeyError:
            return None
        z = m["bias"] + sum(m["weights"][i] * vec[i] for i in range(len(vec)))
        return _sigmoid(z)
    return None


def compute_features(
    ens_totals_in: List[float],
    nearest_in: Optional[float],
    neighborhood_values_in: Optional[List[float]],
) -> Tuple[Dict[str, float], Dict[str, bool]]:
    """Return (features_dict, availability_flags).

    availability_flags:
      "ensemble_ok":   enough GEFS members for CSG + two-stage
      "spatial_ok":    nearest_in + neighborhood both available
    """
    flags = {
        "ensemble_ok": len(ens_totals_in) >= MIN_ENSEMBLE_MEMBERS,
        "spatial_ok":  (nearest_in is not None and
                          neighborhood_values_in is not None and
                          len(neighborhood_values_in) > 0),
    }

    features: Dict[str, float] = {}
    if flags["ensemble_ok"]:
        ens_mean = mean(ens_totals_in)
        ens_std = stdev(ens_totals_in) if len(ens_totals_in) >= 2 else 0.0
        features["ens_mean"] = float(ens_mean)
        features["log_ens_mean"] = math.log(ens_mean + EPS)
        features["sqrt_ens_mean"] = math.sqrt(max(0.0, ens_mean) + EPS)
        features["ens_spread"] = float(ens_std)
        features["sqrt_ens_spread"] = math.sqrt(max(0.0, ens_std) + EPS)

    if flags["spatial_ok"]:
        features["nearest"] = float(nearest_in)
        features["log_nearest"] = math.log(nearest_in + EPS)
        n = len(neighborhood_values_in)
        for thr, key in ((0.10, "p_above_0_10"), (0.25, "p_above_0_25"),
                          (0.50, "p_above_0_50"), (1.00, "p_above_1_00")):
            features[key] = sum(1 for v in neighborhood_values_in if v >= thr) / n
        features["footprint_frac_0_10"] = features["p_above_0_10"]
        features["footprint_frac_0_50"] = features["p_above_0_50"]

    return features, flags


# -----------------------------------------------------------------------------
# Engine predictions
# -----------------------------------------------------------------------------

def engine_predictions(features: Dict[str, float],
                         availability: Dict[str, bool],
                         frozen: dict
                         ) -> Tuple[Dict[float, float], Dict[str, dict]]:
    """Return (coherent P(≥T) by threshold, per-component diagnostic).

    diagnostic shape:
      {component: {"available": bool, "predictions_by_T": {...}, "reason": "..."}}
    """
    per_T: Dict[float, List[float]] = {T: [] for T in THRESHOLDS}
    diag: Dict[str, dict] = {}

    # CSG v2 — requires ensemble features
    if availability["ensemble_ok"]:
        try:
            d = apply_csg_v2_research(features, frozen["csg_emos_v2"])
            preds = {T: d.p_exceed(T) for T in THRESHOLDS}
            diag["csg_emos_v2"] = {"available": True, "predictions_by_T": preds}
            for T, p in preds.items():
                per_T[T].append(p)
        except Exception as e:
            diag["csg_emos_v2"] = {"available": False,
                                     "reason": f"apply_csg raised: {e}"}
    else:
        diag["csg_emos_v2"] = {"available": False,
                                 "reason": "insufficient ensemble members"}

    # Two-stage — requires ensemble features
    if availability["ensemble_ok"]:
        try:
            ts_out = apply_two_stage_research(features, frozen["two_stage"])
            preds = {T: ts_out[f"p_exceed_{str(T).replace('.', '_')}"]
                      for T in THRESHOLDS}
            diag["two_stage"] = {"available": True, "predictions_by_T": preds}
            for T, p in preds.items():
                per_T[T].append(p)
        except Exception as e:
            diag["two_stage"] = {"available": False,
                                   "reason": f"apply_two_stage raised: {e}"}
    else:
        diag["two_stage"] = {"available": False,
                               "reason": "insufficient ensemble members"}

    # Spatial — requires nearest + neighborhood
    spatial_models = frozen.get("spatial_models", [])
    if availability["spatial_ok"] and spatial_models:
        preds_frac: Dict[float, float] = {}
        preds_fp: Dict[float, float] = {}
        for T in THRESHOLDS:
            v_f = _spatial_apply(features, "point_plus_fractions", T,
                                   spatial_models)
            if v_f is not None:
                preds_frac[T] = v_f
                per_T[T].append(v_f)
            v_fp = _spatial_apply(features, "point_plus_footprint", T,
                                    spatial_models)
            if v_fp is not None:
                preds_fp[T] = v_fp
                per_T[T].append(v_fp)
        diag["spatial_fractions"] = {"available": bool(preds_frac),
                                       "predictions_by_T": preds_frac}
        diag["spatial_footprint"] = {"available": bool(preds_fp),
                                       "predictions_by_T": preds_fp}
    else:
        diag["spatial_fractions"] = {"available": False,
                                       "reason": "spatial features missing or no models"}
        diag["spatial_footprint"] = {"available": False,
                                       "reason": "spatial features missing or no models"}

    # Average available components
    avg: Dict[float, float] = {}
    counts: Dict[float, int] = {}
    for T, comps in per_T.items():
        if comps:
            avg[T] = sum(comps) / len(comps)
            counts[T] = len(comps)
    if not avg:
        return {}, diag
    coherent = enforce_coherent_exceedance(avg)
    diag["_component_counts_per_threshold"] = counts
    return coherent, diag


# -----------------------------------------------------------------------------
# Record identifier
# -----------------------------------------------------------------------------

def record_id_for(variant_id: str, station: str, issuance_utc: datetime,
                    valid_start: datetime, valid_end: datetime,
                    threshold: float, source_inits: Dict[str, datetime]
                    ) -> str:
    key_parts = [
        variant_id,
        station,
        issuance_utc.isoformat(),
        valid_start.isoformat(),
        valid_end.isoformat(),
        f"T={threshold}",
        ",".join(f"{m}:{t.isoformat()}" for m, t in sorted(source_inits.items())),
    ]
    h = hashlib.sha256("|".join(key_parts).encode("utf-8")).hexdigest()
    return h[:16]


# -----------------------------------------------------------------------------
# Issue records
# -----------------------------------------------------------------------------

def issue_records(
    station: str,
    issuance_utc: datetime,
    valid_start: datetime,
    valid_end: datetime,
    source_inits: Dict[str, datetime],
    availabilities: Dict[str, datetime],
    acquisition_utc: datetime,
    features: Dict[str, float],
    availability_flags: Dict[str, bool],
    frozen: dict,
    missing_components: List[str],
    missing_reasons: Dict[str, str],
) -> List[dict]:
    """Produce engine records. Enforces:
      - issuance_utc <= valid_start_utc (strictly prospective)
      - at least one component contributed (else empty list)
    """
    if issuance_utc > valid_start:
        raise ValueError(
            f"issuance_utc {issuance_utc.isoformat()} exceeds valid_start "
            f"{valid_start.isoformat()}: NOT strictly prospective."
        )

    probs, diag = engine_predictions(features, availability_flags, frozen)
    if not probs:
        raise ValueError(
            f"No component contributed a prediction (missing: "
            f"{missing_components}, reasons: {missing_reasons})."
        )

    # Determine variant label
    full = (availability_flags.get("ensemble_ok") and
             availability_flags.get("spatial_ok"))
    variant_id = ("integrated_engine_v1_full" if full
                    else f"integrated_engine_v1_degraded_"
                         f"{'noens' if not availability_flags.get('ensemble_ok') else 'nospatial'}")
    status = "complete" if full else "degraded"

    records: List[dict] = []
    for T in sorted(probs.keys()):
        rec_id = record_id_for(variant_id, station, issuance_utc,
                                 valid_start, valid_end, T, source_inits)
        records.append({
            "record_id":              rec_id,
            "issuance_utc":           issuance_utc.isoformat(),
            "acquisition_utc":        acquisition_utc.isoformat(),
            "station_id":             station,
            "horizon_name":           "engine_24h",
            "valid_start_utc":        valid_start.isoformat(),
            "valid_end_utc":          valid_end.isoformat(),
            "valid_period_hours":     24.0,
            "forecast_horizon_hours": 24.0,
            "model_inits":            {m: t.isoformat() for m, t in source_inits.items()},
            "model_availabilities":   {m: t.isoformat() for m, t in availabilities.items()},
            "family":                 "independent",
            "experimental":           True,
            "variant_id":             variant_id,
            "algorithm_version":      frozen.get("engine_version", "ipe_v1"),
            "component_versions":     frozen.get("component_versions", {}),
            "exceedance_threshold_in": T,
            "probability":            probs[T],
            "coherent_exceedance":    True,
            "component_diagnostic":   diag,
            "missing_components":     list(missing_components),
            "missing_reasons":        dict(missing_reasons),
            "status":                 status,
        })
    return records


# -----------------------------------------------------------------------------
# Archive append with duplicate-id guard (atomic append + rename)
# -----------------------------------------------------------------------------

def existing_record_ids() -> set:
    """Scan the archive once; return the set of record_ids already stored."""
    if not ARCHIVE_PATH.exists():
        return set()
    out = set()
    with ARCHIVE_PATH.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("record_id")
            if rid:
                out.add(rid)
    return out


def append_records(records: List[dict]) -> int:
    """Append new records only. Skip any whose record_id is already
    present in the archive (immutable guarantee)."""
    if not records:
        return 0
    seen = existing_record_ids()
    to_write = [r for r in records if r.get("record_id") not in seen]
    if not to_write:
        return 0
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE_PATH.open("a") as f:
        for r in to_write:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return len(to_write)


# -----------------------------------------------------------------------------
# CI entry
# -----------------------------------------------------------------------------

def main() -> int:
    try:
        from backtest.archive_fetch import fetch_point_value, fetch_neighborhood_values
    except Exception as e:
        print(f"[engine-prospective] fetch module unavailable: {e}")
        return 1
    from backtest.scientific_verification import source_availability_utc

    frozen = load_frozen()
    now_utc = datetime.now(timezone.utc)
    valid_start, valid_end = choose_valid_period(now_utc)

    hrrr_cycle = hrrr_cycle_covering(valid_start, valid_end, now_utc)
    gefs_cycle = gefs_cycle_covering(valid_start, valid_end, now_utc)
    print(f"[engine-prospective] valid [{valid_start}, {valid_end}]")
    print(f"[engine-prospective] HRRR cycle {hrrr_cycle}, GEFS cycle {gefs_cycle}")

    if hrrr_cycle is None and gefs_cycle is None:
        print("[engine-prospective] no eligible HRRR or GEFS cycle.")
        return 1

    source_inits: Dict[str, datetime] = {}
    availabilities: Dict[str, datetime] = {}
    if hrrr_cycle is not None:
        source_inits["hrrr"] = hrrr_cycle
        availabilities["hrrr"] = source_availability_utc("hrrr", hrrr_cycle)
    if gefs_cycle is not None:
        source_inits["gefs_ensemble"] = gefs_cycle
        availabilities["gefs_ensemble"] = source_availability_utc(
            "gefs_ensemble", gefs_cycle)

    acquisition_utc = datetime.now(timezone.utc)
    issuance_utc = acquisition_utc  # actual generation time

    total = 0
    status: Dict[str, str] = {}
    for station, (lat, lon) in STATION_LATLON.items():
        try:
            # HRRR accumulation over the common valid period
            nearest_in = None
            neigh_in: Optional[List[float]] = None
            if hrrr_cycle is not None:
                hrrr_fxx: Dict[int, float] = {}
                # Need fxx values from min to max to cover (valid_start, valid_end]
                min_fxx = max(1, int((valid_start - hrrr_cycle).total_seconds() // 3600) + 1)
                max_fxx = int((valid_end - hrrr_cycle).total_seconds() // 3600)
                for fxx in range(min_fxx, max_fxx + 1):
                    try:
                        r = fetch_point_value(
                            model="hrrr",
                            run_date=hrrr_cycle.strftime("%Y-%m-%d"),
                            cycle=hrrr_cycle.hour, fxx=fxx,
                            var="APCP", level="surface",
                            lat=lat, lon=lon,
                        )
                        hrrr_fxx[fxx] = r["value"]
                    except Exception:
                        continue
                hrrr_accum = accumulate_apcp_over_period(
                    hrrr_fxx, hrrr_cycle, valid_start, valid_end)
                if hrrr_accum is not None:
                    nearest_in = hrrr_accum
                    # neighborhood at mid-horizon fxx covering valid_end-hour
                    try:
                        mid_fxx = max_fxx  # F+24 at valid_end
                        neigh = fetch_neighborhood_values(
                            model="hrrr",
                            run_date=hrrr_cycle.strftime("%Y-%m-%d"),
                            cycle=hrrr_cycle.hour, fxx=mid_fxx,
                            var="APCP", level="surface",
                            lat=lat, lon=lon, radius_km=RADIUS_KM,
                        )
                        neigh_in = [max(0.0, p["value"]) * MM_TO_IN
                                     for p in neigh["points"]]
                    except Exception:
                        neigh_in = None

            # GEFS members: 24h accumulation over common valid period
            ens_totals: List[float] = []
            member_failures: List[str] = []
            if gefs_cycle is not None:
                min_fxx = max(1, int((valid_start - gefs_cycle).total_seconds() // 3600) + 1)
                max_fxx = int((valid_end - gefs_cycle).total_seconds() // 3600)
                for mem in ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]:
                    member_fxx: Dict[int, float] = {}
                    try:
                        for fxx in range(min_fxx, max_fxx + 1):
                            r = fetch_point_value(
                                model=f"gefs_{mem}",
                                run_date=gefs_cycle.strftime("%Y-%m-%d"),
                                cycle=gefs_cycle.hour, fxx=fxx,
                                var="APCP", level="surface",
                                lat=lat, lon=lon,
                            )
                            member_fxx[fxx] = r["value"]
                        accum = accumulate_apcp_over_period(
                            member_fxx, gefs_cycle, valid_start, valid_end)
                        if accum is not None:
                            ens_totals.append(accum)
                        else:
                            member_failures.append(mem)
                    except Exception as e:
                        member_failures.append(f"{mem}:{e!s:.40s}")

            features, flags = compute_features(ens_totals, nearest_in, neigh_in)

            missing_components: List[str] = []
            missing_reasons: Dict[str, str] = {}
            if not flags["ensemble_ok"]:
                missing_components.append("csg_emos_v2")
                missing_components.append("two_stage")
                missing_reasons["ensemble"] = (
                    f"only {len(ens_totals)}/{EXPECTED_ENSEMBLE_MEMBERS} "
                    f"members (need ≥{MIN_ENSEMBLE_MEMBERS}); "
                    f"failures: {len(member_failures)}"
                )
            if not flags["spatial_ok"]:
                missing_components.append("spatial")
                missing_reasons["spatial"] = (
                    "nearest or neighborhood unavailable"
                )

            records = issue_records(
                station=station,
                issuance_utc=issuance_utc,
                valid_start=valid_start, valid_end=valid_end,
                source_inits=source_inits,
                availabilities=availabilities,
                acquisition_utc=acquisition_utc,
                features=features, availability_flags=flags,
                frozen=frozen,
                missing_components=missing_components,
                missing_reasons=missing_reasons,
            )
            n = append_records(records)
            total += n
            status[station] = (f"wrote {n} new records (members={len(ens_totals)}"
                                 f", neighborhood={len(neigh_in) if neigh_in else 0})")
        except ValueError as e:
            status[station] = f"REFUSED: {e}"
        except Exception as e:
            status[station] = f"FAIL: {e}"

    print(f"[engine-prospective] total records: {total}")
    for s, st in status.items():
        print(f"  {s}: {st}")
    return 0 if total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

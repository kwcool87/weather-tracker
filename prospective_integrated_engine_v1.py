"""Prospective issuance of Integrated Precipitation Engine V1.

Directive #4: "Issue it prospectively as a separately versioned
experimental forecasting product. Maintain independent component
benchmarks."

For each (station, HRRR cycle) where valid window [init, init+24h]
is still in the future:
  1. Read the HRRR archive for init's APCP values, extract hourly
     accumulation, sum for 24h total.
  2. Fetch GEFS member 24h totals (requires live GEFS data — fall
     back to GEFS mean only if members unavailable).
  3. Compute Integrated Engine V1 features:
       ens_mean, log_ens_mean, sqrt_ens_mean,
       ens_spread, sqrt_ens_spread
     Spatial neighborhood features from HRRR F+24 neighborhood (same
     as prospective_rich_spatial.py).
  4. Apply frozen components: CSG v2, two-stage, spatial.
  5. Average available component P(≥T), coherence project.
  6. Append record to data/prospective_forecasts.jsonl with
       variant_id = integrated_engine_v1
       algorithm_version = ipe_v1
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Optional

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


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _enforce_coherent(probs_by_threshold: Dict[float, float]) -> Dict[float, float]:
    ordered = sorted(probs_by_threshold.keys())
    out: Dict[float, float] = {}
    running_min = probs_by_threshold[ordered[0]]
    out[ordered[0]] = running_min
    for t in ordered[1:]:
        v = probs_by_threshold[t]
        if v > running_min:
            v = running_min
        out[t] = v
        running_min = v
    return out


def load_frozen() -> dict:
    if not ENGINE_FROZEN_PATH.exists():
        raise FileNotFoundError(f"Run freeze_engine_v1_components.py first "
                                 f"({ENGINE_FROZEN_PATH})")
    engine = json.loads(ENGINE_FROZEN_PATH.read_text())
    engine["spatial_models"] = (
        json.loads(SPATIAL_FROZEN_PATH.read_text())
        if SPATIAL_FROZEN_PATH.exists() else []
    )
    return engine


# -----------------------------------------------------------------------------
# Component prediction functions
# -----------------------------------------------------------------------------

def _apply_two_stage(features: Dict[str, float], ts: dict) -> Dict[str, float]:
    x = [features[n] for n in ts["feature_names"]]
    z1 = ts["stage1_b"] + sum(ts["stage1_w"][i] * x[i] for i in range(len(x)))
    p_wet = _sigmoid(z1)
    z2 = ts["stage2_b"] + sum(ts["stage2_w"][i] * x[i] for i in range(len(x)))
    sigma = max(0.1, ts["stage2_res_std"])
    out = {"p_wet": p_wet}
    for T in THRESHOLDS:
        log_T = math.log(T + EPS)
        z = (z2 - log_T) / sigma
        p_amt_ge_T = _normal_cdf(z)
        out[T] = p_wet * p_amt_ge_T
    return out


def _apply_csg(features: Dict[str, float], csg: dict) -> Dict[float, float]:
    """CSG v2 P(≥T) for a single sample's features."""
    from backtest.csg_emos import CSGDist
    sqm = features["sqrt_ens_mean"]
    spr = features["ens_spread"]
    mu = csg["a0"] + csg["a1"] * sqm
    sigma = max(0.01, csg["b0"] + csg["b1"] * spr)
    delta = csg["delta"]
    d = CSGDist(mu, sigma, delta)
    return {T: d.p_exceed(T) for T in THRESHOLDS}


def _apply_spatial(features: Dict[str, float], group: str, T: float,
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


def engine_predictions(features: Dict[str, float], frozen: dict
                         ) -> Dict[float, float]:
    """Produce coherent engine P(≥T) averaging available components."""
    per_T: Dict[float, List[float]] = {T: [] for T in THRESHOLDS}
    # CSG
    try:
        csg_out = _apply_csg(features, frozen["csg_emos_v2"])
        for T, p in csg_out.items():
            per_T[T].append(p)
    except Exception:
        pass
    # Two-stage
    try:
        ts_out = _apply_two_stage(features, frozen["two_stage"])
        for T in THRESHOLDS:
            per_T[T].append(ts_out[T])
    except Exception:
        pass
    # Spatial
    spatial_models = frozen.get("spatial_models", [])
    if spatial_models and "log_nearest" in features:
        for T in THRESHOLDS:
            fkey = {0.10: "p_above_0_10", 0.25: "p_above_0_25",
                     0.50: "p_above_0_50", 1.00: "p_above_1_00"}.get(T)
            if fkey and features.get(fkey) is not None:
                v = _apply_spatial(features, "point_plus_fractions", T,
                                     spatial_models)
                if v is not None:
                    per_T[T].append(v)
            v2 = _apply_spatial(features, "point_plus_footprint", T,
                                  spatial_models)
            if v2 is not None:
                per_T[T].append(v2)

    avg: Dict[float, float] = {}
    for T, comps in per_T.items():
        if comps:
            avg[T] = sum(comps) / len(comps)
    return _enforce_coherent(avg)


# -----------------------------------------------------------------------------
# Feature extraction (live)
# -----------------------------------------------------------------------------

def features_for_station(
    station: str, cycle_dt: datetime,
    ens_totals_in: List[float],
    nearest_in: float,
    neighborhood_values_in: Optional[List[float]] = None,
) -> Dict[str, float]:
    """Assemble the feature dict from pre-fetched inputs.

    ens_totals_in: list of GEFS 24h totals (inches) across members
    nearest_in: HRRR F+24 cumulative at station (inches)
    neighborhood_values_in: optional list of neighborhood cell APCP (inches)
      — if present, spatial features are computed; else spatial component drops.
    """
    ens_mean = mean(ens_totals_in) if ens_totals_in else 0.0
    ens_std = stdev(ens_totals_in) if len(ens_totals_in) >= 2 else 0.0
    feats = {
        "ens_mean":         float(ens_mean),
        "log_ens_mean":     math.log(ens_mean + EPS),
        "sqrt_ens_mean":    math.sqrt(max(0.0, ens_mean) + EPS),
        "ens_spread":       float(ens_std),
        "sqrt_ens_spread":  math.sqrt(max(0.0, ens_std) + EPS),
        "nearest":          float(nearest_in),
        "log_nearest":      math.log(nearest_in + EPS),
    }
    if neighborhood_values_in:
        n = len(neighborhood_values_in)
        for thr, key in ((0.10, "p_above_0_10"), (0.25, "p_above_0_25"),
                          (0.50, "p_above_0_50"), (1.00, "p_above_1_00")):
            feats[key] = sum(1 for v in neighborhood_values_in if v >= thr) / n
            if thr == 0.10:
                feats["footprint_frac_0_10"] = feats[key]
            if thr == 0.50:
                feats["footprint_frac_0_50"] = feats[key]
    return feats


def issue_records(
    station: str, cycle_dt: datetime, now_utc: datetime,
    features: Dict[str, float], frozen: dict,
) -> List[dict]:
    from backtest.scientific_verification import source_availability_utc
    issuance_utc = source_availability_utc("hrrr", cycle_dt)
    if issuance_utc > now_utc:
        raise ValueError(f"cycle {cycle_dt} publication exceeds now")
    valid_start = cycle_dt
    valid_end = cycle_dt + timedelta(hours=24)
    if valid_end <= now_utc:
        raise ValueError("valid period is not prospective")

    coherent = engine_predictions(features, frozen)
    records: List[dict] = []
    for T in sorted(coherent.keys()):
        records.append({
            "issuance_utc":          issuance_utc.isoformat(),
            "station_id":            station,
            "horizon_name":          "engine_24h",
            "valid_start_utc":       valid_start.isoformat(),
            "valid_end_utc":         valid_end.isoformat(),
            "valid_period_hours":    24.0,
            "forecast_horizon_hours": 24.0,
            "model_inits":           {"hrrr": cycle_dt.isoformat()},
            "family":                "independent",
            "experimental":          True,
            "variant_id":            "integrated_engine_v1",
            "algorithm_version":     frozen.get("engine_version", "ipe_v1"),
            "component_versions":    frozen.get("component_versions", {}),
            "exceedance_threshold_in": T,
            "probability":           coherent[T],
            "coherent_exceedance":   True,
            "features_snapshot":     features,
            "status":                "complete",
        })
    return records


def append_records(records: List[dict]) -> int:
    if not records:
        return 0
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE_PATH.open("a") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return len(records)


def main():
    """CI entry: fetch live HRRR + GEFS per station, apply engine, append.
    """
    try:
        from backtest.archive_fetch import fetch_point_value, fetch_neighborhood_values
    except Exception as e:
        print(f"[engine-prospective] fetch module unavailable: {e}")
        return 1
    from backtest.scientific_verification import source_availability_utc

    frozen = load_frozen()
    now_utc = datetime.now(timezone.utc)
    # Latest HRRR cycle whose F+24 is still future
    target_cycle = None
    for h_back in range(0, 8):
        c = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=h_back)
        if source_availability_utc("hrrr", c) > now_utc:
            continue
        if c + timedelta(hours=24) <= now_utc + timedelta(hours=1):
            continue
        target_cycle = c
        break
    if target_cycle is None:
        print("[engine-prospective] No eligible HRRR cycle")
        return 1

    # GEFS cycles are 6-hourly; pick latest with pub-lag satisfied
    gefs_cycle = None
    for h_back in range(0, 12):
        candidate = now_utc.replace(minute=0, second=0, microsecond=0) - timedelta(hours=h_back)
        if candidate.hour not in (0, 6, 12, 18):
            continue
        if source_availability_utc("gefs_ensemble", candidate) > now_utc:
            continue
        gefs_cycle = candidate
        break
    print(f"[engine-prospective] HRRR cycle {target_cycle}, "
           f"GEFS cycle {gefs_cycle}")

    total = 0
    status: Dict[str, str] = {}
    for station, (lat, lon) in STATION_LATLON.items():
        try:
            # HRRR F+24 cumulative at point + neighborhood
            r = fetch_point_value(
                model="hrrr",
                run_date=target_cycle.strftime("%Y-%m-%d"),
                cycle=target_cycle.hour, fxx=24,
                var="APCP", level="surface",
                lat=lat, lon=lon,
            )
            nearest_in = max(0.0, r["value"]) * MM_TO_IN
            try:
                neigh = fetch_neighborhood_values(
                    model="hrrr",
                    run_date=target_cycle.strftime("%Y-%m-%d"),
                    cycle=target_cycle.hour, fxx=24,
                    var="APCP", level="surface",
                    lat=lat, lon=lon, radius_km=RADIUS_KM,
                )
                neigh_in = [max(0.0, p["value"]) * MM_TO_IN for p in neigh["points"]]
            except Exception:
                neigh_in = None

            # GEFS members: fetch APCP at F+24 for each ensemble member
            ens_totals: List[float] = []
            if gefs_cycle is not None:
                for mem in ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]:
                    try:
                        rm = fetch_point_value(
                            model=f"gefs_{mem}",
                            run_date=gefs_cycle.strftime("%Y-%m-%d"),
                            cycle=gefs_cycle.hour, fxx=24,
                            var="APCP", level="surface",
                            lat=lat, lon=lon,
                        )
                        ens_totals.append(max(0.0, rm["value"]) * MM_TO_IN)
                    except Exception:
                        pass

            features = features_for_station(
                station, target_cycle, ens_totals, nearest_in, neigh_in)
            records = issue_records(station, target_cycle, now_utc,
                                      features, frozen)
            n = append_records(records)
            total += n
            status[station] = (
                f"wrote {n} records (n_members={len(ens_totals)}, "
                f"neighborhood_n={len(neigh_in) if neigh_in else 0})"
            )
        except Exception as e:
            status[station] = f"FAIL: {e}"

    print(f"[engine-prospective] total records: {total}")
    for s, st in status.items():
        print(f"  {s}: {st}")
    return 0 if total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

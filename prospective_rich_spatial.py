"""Prospective issuance of frozen rich-spatial probability forecasts.

Directive #3: "Deploy frozen spatial forecasting models experimentally.
Begin prospective issuance of the serialized spatial probability models.
Preserve independent raw HRRR and GEFS benchmarks. Verify coherent
exceedance probabilities, actual source availability and complete
forecast valid periods. Maintain immutable forecast records and
separate algorithm identifiers."

For each station and each run:
  1. Pick the latest HRRR cycle whose F+24 valid period is in the
     future (prospective requirement).
  2. Fetch HRRR APCP@F+24 neighborhood at radius 50 km around the
     station.
  3. Compute features: nearest, log_nearest, footprint_frac_0_10,
     footprint_frac_0_50, p_above_X (fraction of neighborhood cells
     exceeding threshold).
  4. For each frozen model (group x threshold), apply logistic
     coefficients to produce P(≥T).
  5. Enforce coherence across thresholds (pool-adjacent-violators).
  6. Append one record per (group x threshold) to the prospective
     archive with:
       - variant_id            = rich_spatial_<group>
       - algorithm_version     = v2-pr146-corrections
       - exceedance_threshold_in
       - probability
       - source_init_hrrr      = cycle_dt
       - valid_start/end       = [cycle_dt, cycle_dt + 24h]
       - issuance_utc          = source_availability_utc("hrrr", cycle)
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "backtest" / "frozen_rich_spatial_models.json"
ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"
STATION_LATLON = {
    "CMH": (39.99, -82.89),
    "DAY": (39.90, -84.22),
    "IND": (39.72, -86.29),
    "SPI": (39.84, -89.68),
    "FTCY": (39.95, -84.94),
}
RADIUS_KM = 50
EPS = 1e-3


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_frozen_models() -> List[dict]:
    if not FROZEN_PATH.exists():
        raise FileNotFoundError(f"Frozen models missing at {FROZEN_PATH}")
    return json.loads(FROZEN_PATH.read_text())


def compute_neighborhood_features(neighborhood_values_in: List[float],
                                     distances_km: List[float]
                                     ) -> Dict[str, float]:
    """Given neighborhood values (inches, ≥0) and their distances (km) from
    the station, return the feature dict used by the frozen models.

    Features expected:
      - nearest, log_nearest
      - footprint_frac_0_10, footprint_frac_0_50
      - p_above_0_10, p_above_0_25, p_above_0_50, p_above_1_00
    """
    n = len(neighborhood_values_in)
    if n == 0 or len(distances_km) != n:
        raise ValueError("empty or mismatched neighborhood input")
    # "Nearest" grid cell by distance
    nearest_idx = min(range(n), key=lambda i: distances_km[i])
    nearest = float(neighborhood_values_in[nearest_idx])
    log_nearest = math.log(nearest + EPS)
    # Footprint fractions
    def _frac(th):
        return sum(1 for v in neighborhood_values_in if v >= th) / n
    return {
        "nearest":              nearest,
        "log_nearest":          log_nearest,
        "footprint_frac_0_10":  _frac(0.10),
        "footprint_frac_0_50":  _frac(0.50),
        "p_above_0_10":         _frac(0.10),
        "p_above_0_25":         _frac(0.25),
        "p_above_0_50":         _frac(0.50),
        "p_above_1_00":         _frac(1.00),
    }


def apply_frozen_model(model: dict, features: Dict[str, float]) -> float:
    """Apply a single frozen (group, threshold) model to features.
    Returns P(≥threshold) in [0, 1]."""
    names = model["feature_names"]
    means = model["standardize_means"]
    stds = model["standardize_stds"]
    weights = model["weights"]
    bias = model["bias"]
    if len(names) != len(means) or len(names) != len(weights):
        raise ValueError(
            f"Mismatched model dimensions: {len(names)} features, "
            f"{len(means)} means, {len(weights)} weights")
    vec = [(features[n] - means[i]) / stds[i] for i, n in enumerate(names)]
    z = bias + sum(weights[i] * vec[i] for i in range(len(vec)))
    return _sigmoid(z)


def enforce_coherent_exceedance(
    probs_by_threshold: Dict[float, float]
) -> Dict[float, float]:
    """Pool-adjacent-violators across thresholds so
    P(≥0.10) ≥ P(≥0.25) ≥ P(≥0.50) ≥ P(≥1.00).

    Returns a new dict; input unchanged.
    """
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


def spatial_records_for_station(
    station: str, cycle_dt: datetime, now_utc: datetime,
    neighborhood_values_in: List[float], distances_km: List[float],
) -> List[dict]:
    """Produce one archive record per (group x threshold) model."""
    from backtest.scientific_verification import source_availability_utc
    models = load_frozen_models()
    features = compute_neighborhood_features(neighborhood_values_in, distances_km)

    issuance_utc = source_availability_utc("hrrr", cycle_dt)
    if issuance_utc > now_utc:
        raise ValueError(f"cycle {cycle_dt} publication exceeds now {now_utc}")
    valid_start = cycle_dt
    valid_end = cycle_dt + timedelta(hours=24)
    if valid_end <= now_utc:
        raise ValueError(f"valid period {valid_start}..{valid_end} is not "
                          f"prospective relative to now {now_utc}")

    # Group predictions for coherence enforcement
    group_to_threshold_probs: Dict[str, Dict[float, float]] = {}
    for m in models:
        g = m["group"]
        t = float(m["threshold"])
        p = apply_frozen_model(m, features)
        group_to_threshold_probs.setdefault(g, {})[t] = p

    records: List[dict] = []
    for group, probs in group_to_threshold_probs.items():
        coherent = enforce_coherent_exceedance(probs)
        for threshold, probability in sorted(coherent.items()):
            records.append({
                "issuance_utc":          issuance_utc.isoformat(),
                "station_id":            station,
                "horizon_name":          "spatial_24h",
                "valid_start_utc":       valid_start.isoformat(),
                "valid_end_utc":         valid_end.isoformat(),
                "valid_period_hours":    24.0,
                "forecast_horizon_hours": 24.0,
                "model_inits":           {"hrrr": cycle_dt.isoformat()},
                "family":                "independent",
                "experimental":          True,
                "variant_id":            f"rich_spatial_{group}",
                "algorithm_version":     "v2-pr146-corrections",
                "exceedance_threshold_in": threshold,
                "probability":           probability,
                "coherent_exceedance":   True,
                "status":                "complete",
                "features_snapshot":     features,
                "frozen_models_src":     "backtest/frozen_rich_spatial_models.json",
            })
    return records


def append_records(records: List[dict]) -> int:
    """Append to prospective archive; immutable (never overwrites)."""
    if not records:
        return 0
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE_PATH.open("a") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    return len(records)


def main():
    """CI entry point.

    Uses the latest HRRR cycle whose F+24 valid period is still in the
    future (≥1 hour forward). Requires fetch_neighborhood_values from
    backtest.archive_fetch — only runs in CI.
    """
    try:
        from backtest.archive_fetch import fetch_neighborhood_values
    except Exception as e:
        print(f"[rich-spatial] fetch_neighborhood_values unavailable: {e}")
        return 1
    from backtest.scientific_verification import source_availability_utc

    now_utc = datetime.now(timezone.utc)
    # Find latest CANONICAL HRRR cycle such that cycle + 24h > now_utc + 1h.
    # fxx=24 only exists on 00/06/12/18Z runs (off-cycles cap at F+18).
    # Walk back in 1h steps; retry on NoSuchKey (cycle may not be published).
    def _try_cycles():
        for h_back in range(0, 30):
            candidate = (now_utc.replace(minute=0, second=0, microsecond=0)
                          - timedelta(hours=h_back))
            if candidate.hour not in (0, 6, 12, 18):
                continue
            avail = source_availability_utc("hrrr", candidate)
            if avail > now_utc:
                continue
            if candidate + timedelta(hours=24) <= now_utc + timedelta(hours=1):
                continue
            yield candidate

    total_written = 0
    per_station_status: Dict[str, str] = {}
    target_cycle: Optional[datetime] = None
    for station, (lat, lon) in STATION_LATLON.items():
        last_err = None
        for cycle in _try_cycles():
            try:
                res = fetch_neighborhood_values(
                    model="hrrr",
                    run_date=cycle.strftime("%Y-%m-%d"),
                    cycle=cycle.hour,
                    fxx=24,
                    var="APCP",
                    level="surface",
                    lat=lat, lon=lon,
                    radius_km=RADIUS_KM,
                )
                target_cycle = cycle
                break
            except Exception as e:
                last_err = e
                continue
        else:
            per_station_status[station] = f"FAIL: no cycle succeeded ({last_err})"
            continue
        try:
            MM_TO_IN = 0.0393700787
            vals_in = [max(0.0, p["value"]) * MM_TO_IN for p in res["points"]]
            dists_km = [p["distance_km"] for p in res["points"]]
            records = spatial_records_for_station(
                station, target_cycle, now_utc, vals_in, dists_km)
            n = append_records(records)
            total_written += n
            per_station_status[station] = f"wrote {n} records"
        except Exception as e:
            per_station_status[station] = f"FAIL: {e}"

    print(f"[rich-spatial] total records written: {total_written}")
    for s, st in per_station_status.items():
        print(f"  {s}: {st}")
    return 0 if total_written > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

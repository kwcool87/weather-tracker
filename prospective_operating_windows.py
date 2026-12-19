"""Prospective issuance of calibrated HRRR operating-window forecasts.

Directive #7: "Begin issuing calibrated agricultural operating-window
forecasts and corrected ensemble probability forecasts as separately
identified experimental variants."

For each (station, horizon in {1h, 2h, 4h, 6h, 8h, 12h}):
  - pick latest HRRR cycle whose F+1 window is still future
  - read HRRR hourly precip increments F+1..F+horizon
  - compute features: p_dry_binary (all < 0.01"), log(sum + ε)
  - apply frozen logistic to get P(dry over next N hours)
  - append immutable record with variant_id = op_window_hrrr_cal,
    algorithm_version = op_win_hrrr_cal_v1

Records appended to data/prospective_forecasts.jsonl.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
FROZEN_PATH = ROOT / "backtest" / "frozen_operating_window_models.json"
ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"
STATION_LATLON = {
    "CMH": (39.99, -82.89),
    "DAY": (39.90, -84.22),
    "IND": (39.72, -86.29),
    "SPI": (39.84, -89.68),
    "FTCY": (39.95, -84.94),
}
HORIZONS_H = (1, 2, 4, 6, 8, 12)
DRY_THRESHOLD = 0.01
EPS = 1e-3
MM_TO_IN = 0.0393700787


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_frozen() -> dict:
    if not FROZEN_PATH.exists():
        raise FileNotFoundError(f"Frozen models missing at {FROZEN_PATH}")
    return json.loads(FROZEN_PATH.read_text())


def compute_features(hourly_in: List[float], N: int) -> Optional[Dict[str, float]]:
    """Features for the frozen logistic:
      p_dry_binary: 1 if all N hours < 0.01", else 0
      log_hrrr_precip: log(sum_N + ε)
    Returns None if the series has fewer than N hours.
    """
    if N > len(hourly_in):
        return None
    sub = hourly_in[:N]
    p_dry = 1.0 if all(v < DRY_THRESHOLD for v in sub) else 0.0
    log_amt = math.log(sum(sub) + EPS)
    return {"p_dry_hrrr": p_dry, "log_hrrr_precip": log_amt}


def apply_horizon_model(features: Dict[str, float], model: dict) -> float:
    names = model["feature_names"]
    weights = model["weights"]
    bias = model["bias"]
    z = bias + sum(weights[i] * features[names[i]] for i in range(len(names)))
    return _sigmoid(z)


def issue_records_for_station(
    station: str, cycle_dt: datetime, now_utc: datetime,
    hrrr_hourly_in: List[float],
) -> List[dict]:
    from backtest.scientific_verification import source_availability_utc
    frozen = load_frozen()
    issuance_utc = source_availability_utc("hrrr", cycle_dt)
    if issuance_utc > now_utc:
        raise ValueError(f"cycle {cycle_dt} publication exceeds now")

    records: List[dict] = []
    for N in HORIZONS_H:
        model_entry = frozen["per_horizon"].get(f"{N}h")
        if not model_entry or "skip_reason" in model_entry:
            continue
        feats = compute_features(hrrr_hourly_in, N)
        if feats is None:
            continue
        p_dry = apply_horizon_model(feats, model_entry)
        valid_start = issuance_utc
        valid_end = issuance_utc + timedelta(hours=N)
        if valid_end <= now_utc:
            continue  # not prospective
        records.append({
            "issuance_utc":       issuance_utc.isoformat(),
            "station_id":         station,
            "horizon_name":       f"op_window_{N}h",
            "valid_start_utc":    valid_start.isoformat(),
            "valid_end_utc":      valid_end.isoformat(),
            "valid_period_hours": float(N),
            "forecast_horizon_hours": float(N),
            "model_inits":        {"hrrr": cycle_dt.isoformat()},
            "family":             "independent",
            "experimental":       True,
            "variant_id":         "op_window_hrrr_cal",
            "algorithm_version":  frozen.get("algorithm_version", "op_win_hrrr_cal_v1"),
            "probability_dry":    p_dry,
            "probability_wet":    1.0 - p_dry,
            "features_snapshot":  feats,
            "frozen_models_src":  "backtest/frozen_operating_window_models.json",
            "status":             "complete",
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
    try:
        from backtest.archive_fetch import fetch_point_value
    except Exception as e:
        print(f"[op-win-prospective] fetch_point_value unavailable: {e}")
        return 1
    from backtest.scientific_verification import source_availability_utc
    from backtest.precip_metrics import diff_cumulative

    now_utc = datetime.now(timezone.utc)

    def _cycles_to_try():
        """Walk back up to 12 hourly candidates with publication allowance."""
        for h_back in range(0, 12):
            candidate = (now_utc.replace(minute=0, second=0, microsecond=0)
                          - timedelta(hours=h_back))
            avail = source_availability_utc("hrrr", candidate)
            if avail > now_utc:
                continue
            yield candidate

    total = 0
    status: Dict[str, str] = {}
    for station, (lat, lon) in STATION_LATLON.items():
        used_cycle = None
        last_err = None
        fxx_vals: Dict[int, float] = {}
        for cycle in _cycles_to_try():
            try:
                fxx_vals = {}
                for fxx in range(1, 13):
                    r = fetch_point_value(
                        model="hrrr",
                        run_date=cycle.strftime("%Y-%m-%d"),
                        cycle=cycle.hour,
                        fxx=fxx, var="APCP", level="surface",
                        lat=lat, lon=lon,
                    )
                    fxx_vals[fxx] = r["value"]
                used_cycle = cycle
                break
            except Exception as e:
                last_err = e
                continue
        if used_cycle is None:
            status[station] = f"FAIL: no cycle succeeded ({last_err})"
            continue
        try:
            hourly_mm = diff_cumulative(fxx_vals)
            hourly_in = [max(0.0, (hourly_mm.get(fxx) or 0.0)) * MM_TO_IN
                          for fxx in range(1, 13)]
            records = issue_records_for_station(
                station, used_cycle, now_utc, hourly_in)
            n = append_records(records)
            total += n
            status[station] = f"wrote {n} records (cycle {used_cycle.isoformat()})"
        except Exception as e:
            status[station] = f"FAIL: {e}"

    print(f"[op-win-prospective] total records: {total}")
    for s, st in status.items():
        print(f"  {s}: {st}")
    return 0 if total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

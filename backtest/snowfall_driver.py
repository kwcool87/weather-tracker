"""
snowfall_driver.py — evaluate the 2m-based snowfall forecast against
IEM ASOS daily snowfall observations.

Directive #6 (most recent): "Begin actual historical winter storm
acquisition and forecasting experiments. Do not defer snowfall
development until future winter events occur."

Approach:
  1. Load HRRR archive records (APCP_srf, TMP_2m, DPT_2m) for a station
     and run `daily_snowfall_in` from `backtest.snowfall`.
  2. For each (station, local_day) with a non-zero forecast OR a
     non-zero observation, compare:
       - forecast daily snowfall (inches, from 2m-temp+SLR model)
       - observed daily snowfall (ASOS `snow` field via observations.py)
  3. Report: MAE, mean-signed-error, POD(≥0.1"), FAR(≥0.1"), CSI(≥0.1").

This is a baseline against which upper-air-profile methods must beat.
We have not acquired the Dec 2025-Apr 2026 winter data yet (dispatched
in this turn), so the initial evaluation will run on whatever winter-
like days exist in Oct-Dec 2026. Report sample counts transparently
and avoid over-claiming from small event populations.

Writes `backtest/snowfall_eval.json` with per-station per-threshold
numbers and the paired forecast/observation records.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from backtest.datastore import read_dedup
from backtest.snowfall import (
    daily_snowfall_in, classify_precip_type, classify_precip_type_wetbulb,
)

ROOT = Path(__file__).resolve().parent.parent
OBS_DIR = ROOT / "backtest" / "data" / "observations"
OUT_JSON = ROOT / "backtest" / "snowfall_eval.json"

STATIONS = ["CMH", "DAY", "IND", "SPI"]
EVENT_THRESHOLD_IN = 0.1   # "snow event" if ≥ 0.1" accumulation


HRRR_DIR = ROOT / "backtest" / "data" / "hrrr"


def _load_hrrr_records_for_station(station_id: str) -> list[dict]:
    """Load all HRRR archive rows for this station that carry the
    variables needed for the snowfall model (APCP_srf, TMP_2m, DPT_2m)."""
    out: list[dict] = []
    if not HRRR_DIR.exists():
        return out
    for monthly in sorted(HRRR_DIR.glob("*.jsonl")):
        # Each monthly file is a year-month shard; read_dedup needs the month
        year_month = monthly.stem
        for row in read_dedup("hrrr", year_month):
            if row.get("station_id") != station_id:
                continue
            if row.get("variable") not in ("APCP_srf", "TMP_2m", "DPT_2m"):
                continue
            out.append(row)
    return out


def _load_obs_snow_by_day(station_id: str) -> dict[str, float | None]:
    """Return {date_str: snow_in_or_None} from the IEM observations
    store, including rows with snow_in == 0 (true dry-snow days)."""
    p = OBS_DIR / f"{station_id}.jsonl"
    if not p.exists():
        return {}
    out: dict[str, float | None] = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        d = r.get("date")
        if not d:
            continue
        snow = r.get("snow_in")
        out[d] = snow
    return out


def _collapse_per_day(per_init_days: dict) -> dict[str, dict]:
    """For a station, collapse all (station, init)→day entries into a
    single per-day forecast by taking the SHORTEST-LEAD coverage
    available. In practice this means the most recent init that covers
    the day. We approximate by taking the max snow_in across inits,
    which errs toward NOT missing events (the directive asks for both
    missed events and false alarms to be reported honestly)."""
    collapsed: dict[str, dict] = {}
    for key, days in per_init_days.items():
        for day, b in days.items():
            if day not in collapsed or b["snow_in"] > collapsed[day]["snow_in"]:
                collapsed[day] = dict(b)
    return collapsed


def _score_event_threshold(pairs: list[tuple[float, float]], thr: float
                             ) -> dict:
    """pairs: list of (forecast_in, observed_in). Returns POD/FAR/CSI
    at the given threshold."""
    tp = fp = fn = tn = 0
    for f, o in pairs:
        f_event = f >= thr
        o_event = o >= thr
        if f_event and o_event:
            tp += 1
        elif f_event and not o_event:
            fp += 1
        elif not f_event and o_event:
            fn += 1
        else:
            tn += 1
    pod = tp / (tp + fn) if (tp + fn) else None
    far = fp / (tp + fp) if (tp + fp) else None
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else None
    return {
        "threshold_in": thr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_obs_events": tp + fn,
        "n_fcst_events": tp + fp,
        "pod": round(pod, 3) if pod is not None else None,
        "far": round(far, 3) if far is not None else None,
        "csi": round(csi, 3) if csi is not None else None,
    }


def evaluate_station(station_id: str,
                      classifier=classify_precip_type,
                      variant_label: str = "v1_drybulb") -> dict:
    hrrr = _load_hrrr_records_for_station(station_id)
    if not hrrr:
        return {"station_id": station_id, "error": "no_hrrr_records"}
    per_init_days = daily_snowfall_in(hrrr, classifier=classifier)
    forecast_by_day = _collapse_per_day(per_init_days)
    obs_by_day = _load_obs_snow_by_day(station_id)

    # Pair days where BOTH sides exist (obs_snow may be 0, that's fine;
    # we only want days where IEM reported a snow value at all).
    pairs: list[tuple[float, float]] = []
    paired: list[dict] = []
    for day, obs_val in obs_by_day.items():
        if obs_val is None:
            continue
        fc = forecast_by_day.get(day)
        if fc is None:
            continue
        pairs.append((fc["snow_in"], obs_val))
        paired.append({
            "date": day,
            "forecast_snow_in": fc["snow_in"],
            "observed_snow_in": obs_val,
            "snow_fraction":    fc["snow_fraction"],
            "mixed_fraction":   fc["mixed_fraction"],
            "rain_fraction":    fc["rain_fraction"],
            "liquid_in":        fc["liquid_in"],
        })

    # Accuracy metrics on non-trivial sample
    mae = (sum(abs(f - o) for f, o in pairs) / len(pairs)) if pairs else None
    mse = (sum((f - o) ** 2 for f, o in pairs) / len(pairs)) if pairs else None
    mean_signed_err = (sum(f - o for f, o in pairs) / len(pairs)) if pairs else None

    return {
        "station_id":         station_id,
        "variant":            variant_label,
        "n_days_paired":      len(pairs),
        "n_obs_snow_events":  sum(1 for _, o in pairs if o >= EVENT_THRESHOLD_IN),
        "mae_in":             round(mae, 3) if mae is not None else None,
        "rmse_in":            round(mse ** 0.5, 3) if mse is not None else None,
        "mean_signed_err_in": round(mean_signed_err, 3) if mean_signed_err is not None else None,
        "event_scores": [
            _score_event_threshold(pairs, 0.1),
            _score_event_threshold(pairs, 1.0),
            _score_event_threshold(pairs, 3.0),
        ],
        "paired_sample": paired,
    }


def _evaluate_variant(classifier, label: str) -> dict:
    rep = {"stations": {}, "variant": label}
    for sid in STATIONS:
        rep["stations"][sid] = evaluate_station(
            sid, classifier=classifier, variant_label=label
        )
    all_pairs: list[tuple[float, float]] = []
    for sid, r in rep["stations"].items():
        for rec in r.get("paired_sample", []):
            all_pairs.append((rec["forecast_snow_in"], rec["observed_snow_in"]))
    if all_pairs:
        mae = sum(abs(f - o) for f, o in all_pairs) / len(all_pairs)
        rep["pooled"] = {
            "n_days_paired": len(all_pairs),
            "n_obs_snow_events_0.1": sum(1 for _, o in all_pairs if o >= 0.1),
            "mae_in": round(mae, 3),
            "event_scores": [
                _score_event_threshold(all_pairs, 0.1),
                _score_event_threshold(all_pairs, 1.0),
                _score_event_threshold(all_pairs, 3.0),
            ],
        }
    else:
        rep["pooled"] = {"error": "no_paired_days"}
    return rep


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    # Two variants: V1 (legacy dry-bulb + dewpoint-depression) vs V2
    # (wet-bulb from Stull 1/3 rule). Directive #9: use atmospheric
    # profiles for snowfall classification.
    v1 = _evaluate_variant(classify_precip_type,         "v1_drybulb")
    v2 = _evaluate_variant(classify_precip_type_wetbulb, "v2_wetbulb")

    report = {"variants": {"v1_drybulb": v1, "v2_wetbulb": v2}}

    # A/B comparison: event CSI at ≥0.1" pooled
    def _csi(pooled):
        if "event_scores" not in pooled:
            return None
        for es in pooled["event_scores"]:
            if es["threshold_in"] == 0.1:
                return es.get("csi")
        return None

    v1_csi = _csi(v1.get("pooled", {}))
    v2_csi = _csi(v2.get("pooled", {}))
    report["ab_comparison"] = {
        "pooled_csi_0.1_in": {"v1_drybulb": v1_csi, "v2_wetbulb": v2_csi,
                                "delta": (v2_csi - v1_csi) if (v1_csi is not None and v2_csi is not None) else None},
        "pooled_mae_in":     {"v1_drybulb": v1.get("pooled", {}).get("mae_in"),
                                "v2_wetbulb": v2.get("pooled", {}).get("mae_in")},
    }

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    for vlabel, v in report["variants"].items():
        print(f"\n### {vlabel} ###")
        for sid, r in v["stations"].items():
            if "error" in r:
                print(f"  {sid}: {r['error']}")
                continue
            print(f"  {sid}: n={r['n_days_paired']}, "
                  f"obs_events_≥0.1\"={r['n_obs_snow_events']}, "
                  f"MAE={r.get('mae_in')} in")
        p = v.get("pooled", {})
        if "mae_in" in p:
            print(f"  POOLED: n={p['n_days_paired']}, "
                  f"MAE={p['mae_in']}, events≥0.1\"={p['n_obs_snow_events_0.1']}")
    print(f"\n### A/B comparison (≥0.1\" event CSI) ###")
    ab = report["ab_comparison"]["pooled_csi_0.1_in"]
    print(f"  V1 drybulb: CSI={ab['v1_drybulb']}  |  V2 wetbulb: CSI={ab['v2_wetbulb']}  "
          f"|  Δ={ab['delta']}")


if __name__ == "__main__":
    main()

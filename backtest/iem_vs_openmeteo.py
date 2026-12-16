"""
iem_vs_openmeteo.py — compare IEM ASOS gauge hourly precipitation
against Open-Meteo ERA5 hourly precipitation on the same
(station, hour) pairs.

This is directive #3 resolution: determine WHICH hourly source to
trust, now that we have both.

Procedure:
  Match IEM-ASOS hourly records to Open-Meteo hourly records by
  (station, UTC hour). Report:
    - n_matched
    - hourly MAE / RMSE
    - directional bias (IEM - OM)
    - hours where one source says wet and the other dry

If they agree closely, we can treat Open-Meteo as a workable proxy
for IEM. If they disagree systematically, IEM becomes the primary
source and Open-Meteo-based results carry a documented caveat.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IEM_DIR = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly"
OM_DIR  = ROOT / "backtest" / "data" / "observations" / "hourly"
SUMMARY = ROOT / "backtest" / "iem_vs_openmeteo_summary.json"

THRESHOLD_TRACE = 0.01


def _load_iem_hourly(station: str) -> dict[str, float]:
    """{hour_iso: precip_in or None} for a station."""
    path = IEM_DIR / f"{station}.jsonl"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            out[r["valid_utc"]] = r.get("precip_in")
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def _load_openmeteo_hourly(station: str) -> dict[str, float]:
    """
    Open-Meteo hourly observations are stored as per-day JSONL with
    embedded 'hourly' list of {hour_utc, precip_in}. Convert to
    {hour_iso: precip_in}.
    """
    path = OM_DIR / f"{station}.jsonl"
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
            date = r["date"]
            for hour_rec in r.get("hourly", []):
                h = hour_rec["hour_utc"]
                # hour_utc from Open-Meteo is an int 0..23
                iso = f"{date}T{int(h):02d}:00:00+00:00"
                out[iso] = hour_rec.get("precip_in")
        except (json.JSONDecodeError, KeyError):
            continue
    return out


def run():
    stations = ["IND", "CMH", "DAY", "SPI"]  # IEM-mapped

    per_station = {}
    for station in stations:
        iem = _load_iem_hourly(station)
        om  = _load_openmeteo_hourly(station)

        matched_pairs = []
        for hour in sorted(iem.keys()):
            iem_v = iem[hour]
            om_v  = om.get(hour)
            if iem_v is None or om_v is None:
                continue
            matched_pairs.append((iem_v, om_v))

        if not matched_pairs:
            continue

        n = len(matched_pairs)
        diffs = [i - o for i, o in matched_pairs]
        abs_diffs = [abs(d) for d in diffs]
        iem_wet_count = sum(1 for i, _ in matched_pairs if i > THRESHOLD_TRACE)
        om_wet_count  = sum(1 for _, o in matched_pairs if o > THRESHOLD_TRACE)
        iem_wet_om_dry = sum(1 for i, o in matched_pairs
                               if i > THRESHOLD_TRACE and o <= THRESHOLD_TRACE)
        om_wet_iem_dry = sum(1 for i, o in matched_pairs
                               if o > THRESHOLD_TRACE and i <= THRESHOLD_TRACE)
        both_wet = sum(1 for i, o in matched_pairs
                        if i > THRESHOLD_TRACE and o > THRESHOLD_TRACE)
        per_station[station] = {
            "n":               n,
            "iem_wet_hours":   iem_wet_count,
            "om_wet_hours":    om_wet_count,
            "both_wet_hours":  both_wet,
            "iem_only_wet":    iem_wet_om_dry,
            "om_only_wet":     om_wet_iem_dry,
            "mean_abs_diff":   round(sum(abs_diffs) / n, 4),
            "mean_signed_diff": round(sum(diffs) / n, 4),
            "max_abs_diff":    round(max(abs_diffs), 4),
            "rmse":            round((sum(d*d for d in diffs) / n) ** 0.5, 4),
        }

    SUMMARY.write_text(json.dumps({
        "threshold_trace": THRESHOLD_TRACE,
        "stations":        sorted(per_station.keys()),
        "per_station":     per_station,
    }, indent=2))

    print("\n=== IEM ASOS gauge vs Open-Meteo ERA5 hourly (same UTC hours) ===\n")
    print(f"{'Station':<8} {'N':>5} {'|med|':>7} {'|max|':>7} {'bias':>7} "
          f"{'RMSE':>6} {'IEMwet':>7} {'OMwet':>7} {'both':>5} "
          f"{'IEM-only':>9} {'OM-only':>8}")
    print("-" * 100)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        print(f"{st:<8} {r['n']:>5} {r['mean_abs_diff']:>7.4f} "
              f"{r['max_abs_diff']:>7.4f} {r['mean_signed_diff']:>+7.4f} "
              f"{r['rmse']:>6.4f} {r['iem_wet_hours']:>7} "
              f"{r['om_wet_hours']:>7} {r['both_wet_hours']:>5} "
              f"{r['iem_only_wet']:>9} {r['om_only_wet']:>8}")

    print("\nKey:")
    print("  IEMwet = hours IEM gauge saw > 0.01 in")
    print("  OMwet  = hours Open-Meteo ERA5 saw > 0.01 in")
    print("  both   = hours both agreed wet")
    print("  IEM-only = IEM wet, OM dry")
    print("  OM-only  = OM  wet, IEM dry")


if __name__ == "__main__":
    run()

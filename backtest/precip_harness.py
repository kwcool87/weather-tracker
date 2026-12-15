"""
precip_harness.py — walk-forward precipitation backtest at the replica
stations, with the HRRR APCP archive that just landed on main.

Per (station, model_run, local_ET_day):

  1. Load APCP records from backtest/data/hrrr/*.jsonl for the station
     (cumulative, kg/m² since model init).
  2. Apply `precip_metrics.diff_cumulative` to recover hourly
     increments. Handle gaps explicitly (None rather than imputing).
  3. Convert kg/m² (= mm) to inches.
  4. Sum into the local-ET calendar day.
  5. Join against IEM `pday` observations for that station / day.
  6. Score with `precip_metrics`: daily MAE, bias, and contingency +
     Brier at thresholds 0.01" / 0.10" / 0.50".

Report per-station per-lead:
  - Daily accumulation MAE (vs IEM pday)
  - Bias (mean forecast - obs)
  - POD / FAR / CSI / bias_score at 0.01"
  - Brier at 0.01" (as a probabilistic score treating the deterministic
    forecast as prob = 1 when > 0.01" else 0 — a lower bound; a better
    probabilistic measure needs ensemble members)

Writes backtest/precip_results.jsonl + precip_summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.precip_metrics import (
    diff_cumulative, mae, bias, contingency_table,
    pod, far, csi, bias_score, brier,
    THRESHOLD_TRACE, THRESHOLD_MODERATE, THRESHOLD_HEAVY,
)
from backtest.archive_loader import load_archive, load_observations

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "precip_results.jsonl"
SUMMARY_PATH = ROOT / "backtest" / "precip_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

MM_PER_KG_M2 = 1.0           # kg/m² of water = 1 mm liquid equivalent
MM_TO_IN = 0.0393700787

# Accumulation-period integrity gate. Observations are daily totals
# (24-hour MRMS QPE). To compare apples-to-apples we require that the
# forecast's hourly series for the local day covers at least this many
# of the 24 hours. Below that, the forecast is a partial-day accumulation
# and will systematically understate — scoring it against a full-day
# observation would manufacture a spurious dry bias.
MIN_COVERAGE_HOURS = 20

THRESHOLDS = [
    ("trace",    THRESHOLD_TRACE),
    ("moderate", THRESHOLD_MODERATE),
    ("heavy",    THRESHOLD_HEAVY),
]


def daily_apcp_in(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    records: APCP_srf records (one per fxx per station).
    Returns {(station, init_iso): {local_date_iso:
                                    {"accum_in": float, "n_hours": int}}}

    Steps:
      1. Group by (station, init)
      2. Build {fxx: cumulative_kg_per_m2}
      3. Difference to hourly, convert to inches
      4. Assign each hourly increment to the local-ET calendar day of
         its valid_time, sum. Count the number of distinct hours per
         local day so the harness can enforce a coverage gate before
         scoring.
    """
    by_init = defaultdict(dict)
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["model"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"accum_in": 0.0, "n_hours": 0}))
    for (station, model, init_iso), fxx_cum in by_init.items():
        hourly_kgm2 = diff_cumulative(fxx_cum)
        init_dt = datetime.fromisoformat(init_iso)
        for fxx, kgm2 in hourly_kgm2.items():
            if kgm2 is None:
                continue
            valid_utc = init_dt + __import__("datetime").timedelta(hours=fxx)
            local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
            bucket = out[(station, init_iso)][local_day]
            bucket["accum_in"] += kgm2 * MM_PER_KG_M2 * MM_TO_IN
            bucket["n_hours"] += 1
    return out


def run():
    records = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    print(f"Loaded {len(records)} APCP records across "
          f"{len({r['station_id'] for r in records})} stations")

    daily = daily_apcp_in(records)
    obs = load_observations()

    # Flatten to (station, init, target_date, lead_days, forecast_in,
    # observed_in) for every forecast daily total that has an observation
    # AND meets the 24-hour coverage gate.
    rows: list[dict] = []
    skipped_partial = 0
    for (station, init_iso), by_day in daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        init_local_day = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        for day, bucket in by_day.items():
            f_in    = bucket["accum_in"]
            n_hours = bucket["n_hours"]
            f_date = datetime.fromisoformat(day).date()
            i_date = datetime.fromisoformat(init_local_day).date()
            lead = (f_date - i_date).days
            # Enforce accumulation-period integrity: the forecast must
            # cover near-full 24 hours of the local day, else comparing
            # its total to a 24-hour MRMS observation manufactures a
            # systematic dry bias.
            if n_hours < MIN_COVERAGE_HOURS:
                skipped_partial += 1
                continue
            o_rec = obs.get(station, {}).get(day)
            if not o_rec:
                continue
            o_in = o_rec.get("precip_in")
            if o_in is None:
                # NEVER treat a missing observation as zero precipitation.
                # Explicit skip, not implicit impute.
                continue
            rows.append({
                "station_id":   station,
                "init":         init_iso,
                "target_date":  day,
                "lead_days":    lead,
                "n_hours":      n_hours,
                "precip_source": o_rec.get("precip_source"),
                "forecast_in":  round(f_in, 3),
                "observed_in":  round(o_in, 3),
                "abs_error":    round(abs(f_in - o_in), 3),
                "signed_error": round(f_in - o_in, 3),
            })
    print(f"Scored {len(rows)} rows; skipped {skipped_partial} partial-coverage days "
          f"(< {MIN_COVERAGE_HOURS} h coverage)")

    # Append to JSONL
    with open(RESULTS_LOG, "w") as fp:
        for r in rows:
            fp.write(json.dumps(r) + "\n")

    # Summarise per (station, lead)
    by_station_lead = defaultdict(list)
    for r in rows:
        by_station_lead[(r["station_id"], r["lead_days"])].append(r)

    summary = {}
    for (station, lead), rs in sorted(by_station_lead.items()):
        if len(rs) < 10:
            continue   # tiny samples not worth scoring
        fs = [r["forecast_in"] for r in rs]
        os = [r["observed_in"] for r in rs]
        rec = {
            "station":   station,
            "lead_days": lead,
            "n":         len(rs),
            "mae":       round(mae(fs, os), 4),
            "bias":      round(bias(fs, os), 4),
            "threshold_scores": {},
        }
        for name, thr in THRESHOLDS:
            ct = contingency_table(fs, os, threshold=thr)
            # Brier where we treat the deterministic forecast's wetness
            # as prob = 1 or 0. This is an upper-bound Brier for a
            # deterministic model (a calibrated probabilistic model
            # would score better); included as a baseline.
            ps = [1.0 if f > thr else 0.0 for f in fs]
            obs_bin = [1.0 if o > thr else 0.0 for o in os]
            rec["threshold_scores"][name] = {
                "threshold_in": thr,
                "ct":        ct,
                "pod":       round(pod(ct), 4) if pod(ct) == pod(ct) else None,
                "far":       round(far(ct), 4) if far(ct) == far(ct) else None,
                "csi":       round(csi(ct), 4) if csi(ct) == csi(ct) else None,
                "bias_score": round(bias_score(ct), 4) if bias_score(ct) == bias_score(ct) else None,
                "brier_det":  round(brier(ps, obs_bin), 4),
            }
        summary[f"{station}|{lead}"] = rec

    out = {
        "n_rows":      len(rows),
        "stations":    sorted({r["station_id"] for r in rows}),
        "thresholds":  THRESHOLDS,
        "summary":     summary,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout report
    print(f"\nScored {len(rows)} (station, init, day) rows\n")
    print(f"=== Daily accumulation MAE (in) & Brier at 0.01\" ===\n")
    print(f"{'Station':<6} {'Lead':>5} {'N':>4} {'MAE(in)':>8} {'Bias(in)':>9} "
          f"{'POD':>6} {'FAR':>6} {'CSI':>6} {'Brier@0.01':>11}")
    print("-" * 75)
    for key, rec in sorted(summary.items()):
        t = rec["threshold_scores"]["trace"]
        pod_v = t['pod'] if t['pod'] is not None else float('nan')
        far_v = t['far'] if t['far'] is not None else float('nan')
        csi_v = t['csi'] if t['csi'] is not None else float('nan')
        print(f"{rec['station']:<6} {rec['lead_days']:>5} {rec['n']:>4} "
              f"{rec['mae']:>8.4f} {rec['bias']:>+9.4f} "
              f"{pod_v:>6.3f} {far_v:>6.3f} {csi_v:>6.3f} "
              f"{t['brier_det']:>11.4f}")


if __name__ == "__main__":
    run()

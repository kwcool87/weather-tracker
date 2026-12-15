"""
multimodel_nbm_pop.py — evaluate NBM's probability-of-precip ≥ 0.254 mm
as a P(wet) signal against ground truth.

The record my acquisition selected for NBM APCP is actually probability-
of-exceedance-of-trace, NOT deterministic QPF. See source_idx:
  APCP:surface:0-1 hour acc fcst:prob >0.254:prob fcst 255/255

So instead of using it as an amount, use it as a probability. At each
lead 0 target date, aggregate the 24 per-hour NBM probabilities into a
single day-wide P(any trace rain in the day) using:

  P_day = 1 - prod_{h=1..24}(1 - p_h/100)

(assumes approximate independence of hourly events; this is the standard
compound-probability-over-N-intervals formula. It's an upper bound on
truly dependent events but a reasonable aggregation when p_h is small.)

Score against observed day-wet (MRMS daily > 0.01"): Brier, reliability.
Compare against two-stage logistic Stage-1 p_wet at the same stations.

If NBM-PoP substantially beats Stage-1, that's a free probability signal.
If not, it's useful calibration context.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_metrics import brier, THRESHOLD_TRACE

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "nbm_pop_summary.json"
ROWS_LOG     = ROOT / "backtest" / "nbm_pop_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_COVERAGE_HOURS = 20


def _daily_p_wet_from_nbm(records: list[dict]) -> dict[tuple, dict[str, dict]]:
    """
    records: NBM APCP_srf rows (which carry hourly PoP in percent in the
    `value` field, per prob >0.254:prob fcst).

    Returns {(station, init_iso): {local_day: {"p_day": float, "n_hours": int}}}
    where p_day = 1 - prod(1 - p_h/100) over the hours in that local day.
    """
    # Step 1: group by (station, init); aggregate hourly 1-p contributions
    # into (local_day) buckets
    by_init = defaultdict(lambda: defaultdict(dict))
    for r in records:
        if r.get("variable") != "APCP_srf":
            continue
        by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

    out: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for (station, init_iso), fxx_vals in by_init.items():
        init_dt = datetime.fromisoformat(init_iso)
        # Compound 1-p per local day
        compound_1_minus_p: dict[str, float] = {}
        n_hours: dict[str, int] = defaultdict(int)
        for fxx, p_pct in fxx_vals.items():
            # Clamp to 0..100 — some NBM records occasionally publish
            # negative near-zero values from spline artifacts
            p = max(0.0, min(100.0, p_pct)) / 100.0
            valid_utc = init_dt + timedelta(hours=fxx)
            local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
            prev = compound_1_minus_p.get(local_day, 1.0)
            compound_1_minus_p[local_day] = prev * (1.0 - p)
            n_hours[local_day] += 1
        for day, prod_1mp in compound_1_minus_p.items():
            out[(station, init_iso)][day] = {
                "p_day": 1.0 - prod_1mp,
                "n_hours": n_hours[day],
            }
    return out


def _lead_zero_p(daily: dict, station: str) -> dict[str, float]:
    """
    For a station, return {target_date: p_day} at lead 0 (init day ==
    target day), requiring MIN_COVERAGE_HOURS of coverage.
    """
    out: dict[str, float] = {}
    for (st, init_iso), by_day in daily.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        rec = by_day.get(init_local)
        if not rec or rec["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(rec["p_day"], 4)
    return out


def run():
    archive = [r for r in load_archive("nbm") if r.get("variable") == "APCP_srf"]
    daily = _daily_p_wet_from_nbm(archive)
    obs = load_observations()

    all_rows: list[dict] = []
    per_station: dict = {}

    for station in sorted(obs.keys()):
        per_day = _lead_zero_p(daily, station)
        station_obs = obs.get(station, {})
        matched = sorted(
            set(per_day.keys())
            & {d for d, r in station_obs.items() if r.get("precip_in") is not None}
        )
        if len(matched) < 20:
            continue

        preds = []
        actual = []
        for d in matched:
            p = per_day[d]
            o = station_obs[d]["precip_in"]
            o_wet = 1.0 if o > THRESHOLD_TRACE else 0.0
            preds.append(p)
            actual.append(o_wet)
            all_rows.append({
                "station": station, "target_date": d,
                "nbm_p_day": p, "observed_wet": o_wet, "observed_in": o,
            })

        # Reliability bins
        bins = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
        reliability = []
        for lo, hi in bins:
            bin_pairs = [(p, a) for p, a in zip(preds, actual) if lo <= p < hi]
            if bin_pairs:
                mean_p = sum(p for p, _ in bin_pairs) / len(bin_pairs)
                obs_frac = sum(a for _, a in bin_pairs) / len(bin_pairs)
                reliability.append({
                    "bin": [lo, hi], "n": len(bin_pairs),
                    "mean_forecast": round(mean_p, 3),
                    "observed_freq": round(obs_frac, 3),
                })

        per_station[station] = {
            "n": len(preds),
            "brier_nbm_pop":    round(brier(preds, actual), 4),
            "brier_climatology": round(
                brier([sum(actual) / len(actual)] * len(actual), actual), 4),
            "base_rate":        round(sum(actual) / len(actual), 3),
            "reliability_bins": reliability,
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")

    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "summary":  per_station,
    }, indent=2))

    print("\n=== NBM probability-of-trace at lead 0 ===\n")
    print(f"{'Station':<8} {'N':>4} {'NBM Brier':>10} {'Clim Brier':>12} "
          f"{'Base rate':>10}  Skill")
    print("-" * 60)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        skill = (r["brier_climatology"] - r["brier_nbm_pop"]) / r["brier_climatology"]
        marker = " [better]" if skill > 0 else " [worse]"
        print(f"{st:<8} {r['n']:>4} {r['brier_nbm_pop']:>10.4f} "
              f"{r['brier_climatology']:>12.4f} {r['base_rate']:>10.3f}  "
              f"{skill:>+.3f}{marker}")

    print("\nReliability (did forecast prob match observed frequency?)")
    for st in sorted(per_station.keys()):
        rec = per_station[st]
        print(f"\n  {st}:")
        print(f"    {'Bin':<12} {'N':>4} {'Mean fcst':>10} {'Obs freq':>10}")
        for rb in rec["reliability_bins"]:
            print(f"    [{rb['bin'][0]:.2f}, {rb['bin'][1]:.2f})  "
                  f"{rb['n']:>4} {rb['mean_forecast']:>10.3f} "
                  f"{rb['observed_freq']:>10.3f}")


if __name__ == "__main__":
    run()

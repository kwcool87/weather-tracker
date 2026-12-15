"""
multistation_harness.py — walk-forward backtest at the replica stations
using the AWS-archived forecasts and IEM observations acquired via
`backtest.acquire` and `backtest.observations`.

Scope note: the archive currently contains HRRR 06Z only. With a
single model there is nothing to blend — "V1 equal mean of one source"
IS HRRR. The methodological experiments we care about collapse:

  raw_hrrr                  – the untouched archive forecast
  hrrr_meanbias             – same with per-station mean signed-error
                              subtraction (the V1b equivalent)
  hrrr_medianbias           – with per-station median signed-error
                              subtraction (the V3m equivalent on precip
                              translated to temp; robust summary)

This is still the interesting question: does the SIGN and SIZE of
HRRR's temperature bias transfer across stations? If FTCY was warm-
biased by +3-5 °F on overnight lows (which drove the big V1b win on
the live data), do IND / DAY / CMH / SPI show similar bias? If so,
the methodology is portable. If not, bias correction is site-specific
and the V1b win doesn't generalise.

Output: `backtest/multistation_results.jsonl` with one row per
(station, variant, lead, target_date). Matched-sample bootstrap is a
follow-up — this PR answers the first-order question: what's the raw
HRRR MAE per station, and does a per-station mean-bias correction move
it in the right direction?
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import Optional

from backtest.archive_loader import (
    load_archive, daily_rows_from_archive, load_observations,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "multistation_results.jsonl"
SUMMARY_PATH = ROOT / "backtest" / "multistation_summary.json"

# Minimum training observations before we trust a per-(station, lead)
# bias estimate. Below this we don't bias-correct — we score the raw
# forecast only.
MIN_TRAIN_N = 15


def _collect_pairs(station_rows, obs, variable):
    """Return [(logged_date, target_date, lead, forecast, observed)] for a variable."""
    out = []
    for r in station_rows:
        f = r.get(variable)
        if f is None:
            continue
        o_row = obs.get(r["target_date"])
        if not o_row:
            continue
        o = o_row.get(variable)
        if o is None:
            continue
        out.append((r["logged_date"], r["target_date"],
                    r["lead_days"], f, o))
    return out


def _bias_from(training_pairs, agg):
    """training_pairs: [(logged, target, lead, f, o)]. Return agg(signed error) or None."""
    signed = [f - o for (_, _, _, f, o) in training_pairs]
    if not signed:
        return None
    return agg(signed)


def walk_forward_station(station_rows, station_obs, variable):
    """
    For each (logged_date, lead, target_date) in station_rows, compute
    the training window = all pairs with logged_date < this logged_date,
    and apply unconditional mean/median bias corrections.

    Returns list of result dicts per scored day.
    """
    pairs = _collect_pairs(station_rows, station_obs, variable)
    if not pairs:
        return []
    # Sort by logged_date so the walk-forward cutoff is simple
    pairs.sort(key=lambda p: (p[0], p[2]))

    # For each (lead), accumulate training pairs with EARLIER logged dates
    # (i.e. walk-forward). We iterate pairs in order and for each pair
    # at index i, build training from pairs[0..i-1] restricted to the
    # same lead.
    out = []
    for i, (logged, target, lead, f, o) in enumerate(pairs):
        training = [p for p in pairs[:i]
                    if p[2] == lead and p[0] < logged]
        n_train = len(training)
        mean_bias = _bias_from(training, mean) if n_train >= MIN_TRAIN_N else None
        med_bias  = _bias_from(training, median) if n_train >= MIN_TRAIN_N else None

        row_base = {
            "logged_date": logged,
            "target_date": target,
            "lead_days":   lead,
            "variable":    variable,
            "n_train":     n_train,
        }
        # raw forecast
        out.append({**row_base, "variant": "hrrr_raw",
                    "forecast": f, "observed": o,
                    "abs_error": abs(f - o), "signed_error": f - o})
        # mean-bias correction (V1b equivalent)
        if mean_bias is not None:
            f_corr = f - mean_bias
            out.append({**row_base, "variant": "hrrr_meanbias",
                        "forecast": round(f_corr, 2), "observed": o,
                        "abs_error": abs(f_corr - o), "signed_error": f_corr - o,
                        "bias_applied": round(mean_bias, 3)})
        # median-bias correction (V3m equivalent)
        if med_bias is not None:
            f_corr = f - med_bias
            out.append({**row_base, "variant": "hrrr_medianbias",
                        "forecast": round(f_corr, 2), "observed": o,
                        "abs_error": abs(f_corr - o), "signed_error": f_corr - o,
                        "bias_applied": round(med_bias, 3)})
    return out


def run():
    archive = load_archive("hrrr")
    daily = daily_rows_from_archive(archive, model_name="hrrr_archive")
    obs_by_station = load_observations()

    # Group forecast rows by station
    by_station = defaultdict(list)
    for r in daily:
        by_station[r["station_id"]].append(r)

    result_rows = []
    per_station_summary = defaultdict(lambda: defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))))
    # per_station_summary[station][variant][variable][lead] = [abs_errs]

    for station, rows in by_station.items():
        # Only score stations we have observations for
        obs = obs_by_station.get(station)
        if not obs:
            continue
        for variable in ("high", "low"):
            scored = walk_forward_station(rows, obs, variable)
            for s in scored:
                s["station_id"] = station
                result_rows.append(s)
                per_station_summary[station][s["variant"]][variable][s["lead_days"]].append(s)

    # Write rows JSONL
    with open(RESULTS_LOG, "w") as fp:
        for r in result_rows:
            fp.write(json.dumps(r) + "\n")

    # Summarise
    summary = {}
    for station, by_var in per_station_summary.items():
        summary[station] = {}
        for variant, by_v in by_var.items():
            summary[station][variant] = {}
            for variable, by_l in by_v.items():
                summary[station][variant][variable] = {}
                for lead, rs in by_l.items():
                    abs_errs = [r["abs_error"] for r in rs]
                    signed = [r["signed_error"] for r in rs]
                    summary[station][variant][variable][lead] = {
                        "n":    len(abs_errs),
                        "mae":  round(mean(abs_errs), 3),
                        "bias": round(mean(signed), 3),
                    }
    out = {
        "n_rows":    len(result_rows),
        "stations":  sorted(per_station_summary.keys()),
        "summary":   summary,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout report
    print(f"\nMulti-station walk-forward — HRRR archive")
    print(f"Scored {len(result_rows)} rows across {len(summary)} stations")
    for station in sorted(summary):
        print(f"\n=== {station} ===")
        for variable in ("high", "low"):
            print(f"  [{variable}]")
            # Union of leads across variants, sorted
            leads = sorted({
                lead for by_v in summary[station].values()
                for v, by_l in by_v.items() if v == variable
                for lead in by_l.keys()
            })
            print(f"  {'Lead':<5} " + " ".join(f"{v:>18}" for v in
                   ("hrrr_raw", "hrrr_meanbias", "hrrr_medianbias")))
            for lead in leads:
                parts = [f"{lead:<5}"]
                for variant in ("hrrr_raw", "hrrr_meanbias", "hrrr_medianbias"):
                    cell = summary[station].get(variant, {}).get(variable, {}).get(lead)
                    if cell is None:
                        parts.append(f"{'—':>18}")
                    else:
                        parts.append(
                            f"MAE={cell['mae']:>4} n={cell['n']:>3}".rjust(18)
                        )
                print(" ".join(parts))

    return out


if __name__ == "__main__":
    run()

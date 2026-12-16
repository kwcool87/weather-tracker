"""
model_disagreement_spread.py — does cross-model disagreement predict
precipitation forecast error?

The directive lists "ensemble spread" as a key atmospheric predictor.
We don't have GEFS individual members (would need 31 member archives),
but we DO have {HRRR, GFS, GEFS mean} — 3 different models that
effectively act as a mini-ensemble. Their disagreement captures some
of the same signal as true ensemble spread.

Define disagreement = stdev(HRRR, GFS, GEFS_mean) in inches.

Hypothesis: forecast |error| should correlate with disagreement.
If yes, we have a confidence signal that can be published alongside
the GEFS mean amount forecast.

Procedure:
  Walk-forward per station, same lead-0 setup.
  For each day with all three models: compute disagreement (sample
  std across 3 predictions) and observed |err| from GEFS mean.
  Report Pearson, Spearman correlations between disagreement and
  absolute error.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev, pstdev
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "model_disagreement_summary.json"
ROWS_LOG     = ROOT / "backtest" / "model_disagreement_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = mean(xs); my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx2 = sum((x - mx) ** 2 for x in xs)
    dy2 = sum((y - my) ** 2 for y in ys)
    if dx2 == 0 or dy2 == 0:
        return 0.0
    return num / math.sqrt(dx2 * dy2)


def _mid_ranks(vals: list[float]) -> list[float]:
    """Return mid-ranks (average rank for tied values)."""
    n = len(vals)
    sorted_idx = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        # Find end of tie group
        while j + 1 < n and vals[sorted_idx[j + 1]] == vals[sorted_idx[i]]:
            j += 1
        # Average rank for the tie block (positions i..j, 1-indexed: i+1..j+1)
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[sorted_idx[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation with proper mid-rank handling for ties.
    See _mid_ranks — the previous implementation assigned sequential
    ranks to tied values, which artificially inflated the rank
    correlation when many days shared zero disagreement + zero error
    (dry-day cluster). Classical statistics texts specify mid-ranks.
    """
    return _pearson(_mid_ranks(xs), _mid_ranks(ys))


def _lead_zero(daily_by_init: dict, station: str) -> dict[str, float]:
    out = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = datetime.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 3)
    return out


def run():
    daily_by_model = {}
    for model in ("hrrr", "gfs", "gefs_mean"):
        archive = [r for r in load_archive(model) if r.get("variable") == "APCP_srf"]
        daily_by_model[model] = daily_apcp_in_per_model(archive, model)
    obs = load_observations()

    all_rows = []
    per_station = {}

    for station in sorted(obs.keys()):
        fx = {m: _lead_zero(daily_by_model[m], station)
              for m in ("hrrr", "gfs", "gefs_mean")}
        common = sorted(
            set(fx["hrrr"].keys()) & set(fx["gfs"].keys())
            & set(fx["gefs_mean"].keys())
            & {d for d, r in obs[station].items() if r.get("precip_in") is not None}
        )
        if len(common) < 15:
            continue

        disagreements = []
        abs_errors   = []
        actual_wet   = []
        for d in common:
            h = fx["hrrr"][d]; g = fx["gfs"][d]; m = fx["gefs_mean"][d]
            o = obs[station][d]["precip_in"]
            disagreement = pstdev([h, g, m])
            abs_err = abs(m - o)   # Score GEFS mean against actual
            disagreements.append(disagreement)
            abs_errors.append(abs_err)
            actual_wet.append(1.0 if o > 0.01 else 0.0)
            all_rows.append({
                "station": station, "target_date": d,
                "hrrr": h, "gfs": g, "gefs_mean": m, "observed": o,
                "disagreement": round(disagreement, 4),
                "abs_error_gefs": round(abs_err, 4),
                "wet": 1 if o > 0.01 else 0,
            })

        # Compute wet-only correlations
        wet_idx = [i for i, w in enumerate(actual_wet) if w == 1.0]
        dry_idx = [i for i, w in enumerate(actual_wet) if w == 0.0]
        wet_d = [disagreements[i] for i in wet_idx]
        wet_e = [abs_errors[i]    for i in wet_idx]
        dry_d = [disagreements[i] for i in dry_idx]
        dry_e = [abs_errors[i]    for i in dry_idx]

        # Partial correlation: control for wet/dry by regressing both
        # variables on actual_wet (binary indicator), then correlate
        # the residuals. This isolates "within-regime" signal.
        def _residuals(xs, zs):
            # Residuals from regressing xs on zs (simple linear)
            mz = sum(zs) / len(zs)
            mx = sum(xs) / len(xs)
            num = sum((x - mx) * (z - mz) for x, z in zip(xs, zs))
            den = sum((z - mz) ** 2 for z in zs)
            if den == 0:
                return [x - mx for x in xs]
            slope = num / den
            intercept = mx - slope * mz
            return [x - (intercept + slope * z) for x, z in zip(xs, zs)]

        resid_d = _residuals(disagreements, actual_wet)
        resid_e = _residuals(abs_errors,    actual_wet)

        per_station[station] = {
            "n":           len(common),
            "n_wet":       len(wet_idx),
            "n_dry":       len(dry_idx),
            "mean_disagreement_in": round(mean(disagreements), 4),
            "mean_abs_error_in":    round(mean(abs_errors), 4),
            # Pooled correlations (include dry/wet confound)
            "pearson_pooled":       round(_pearson(disagreements, abs_errors), 3),
            "spearman_pooled":      round(_spearman(disagreements, abs_errors), 3),
            # Partial correlation (residualise out wet-dry indicator)
            "pearson_partial_wetdry":  round(_pearson(resid_d, resid_e), 3),
            "spearman_partial_wetdry": round(_spearman(resid_d, resid_e), 3),
            # Wet-only
            "pearson_wet_only":     (round(_pearson(wet_d, wet_e), 3)
                                       if len(wet_idx) >= 10 else None),
            "spearman_wet_only":    (round(_spearman(wet_d, wet_e), 3)
                                       if len(wet_idx) >= 10 else None),
            # Dry-only
            "pearson_dry_only":     (round(_pearson(dry_d, dry_e), 3)
                                       if len(dry_idx) >= 10 else None),
            "spearman_dry_only":    (round(_spearman(dry_d, dry_e), 3)
                                       if len(dry_idx) >= 10 else None),
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Does model disagreement predict precip forecast error? ===\n")
    print("Statistics:")
    print("  pooled          : raw correlation (includes wet/dry confound)")
    print("  partial_wetdry  : residualised against wet/dry indicator")
    print("  wet_only        : within rainy days (N_wet, independent signal)")
    print("  dry_only        : within dry days (N_dry)\n")
    print(f"{'Station':<8} {'N':>4} {'Nw':>3} {'Nd':>3}  "
          f"{'r_pool':>7} {'rho_pool':>8}  "
          f"{'r_part':>7} {'rho_part':>8}  "
          f"{'r_wet':>7} {'rho_wet':>7}  "
          f"{'r_dry':>7} {'rho_dry':>7}")
    print("-" * 110)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        def _fmt(v, w=7):
            return (f"{v:>+{w}.3f}") if v is not None else f"{'n/a':>{w}}"
        print(f"{st:<8} {r['n']:>4} {r['n_wet']:>3} {r['n_dry']:>3}  "
              f"{_fmt(r['pearson_pooled']):>7} {_fmt(r['spearman_pooled'], 8):>8}  "
              f"{_fmt(r['pearson_partial_wetdry']):>7} {_fmt(r['spearman_partial_wetdry'], 8):>8}  "
              f"{_fmt(r['pearson_wet_only']):>7} {_fmt(r['spearman_wet_only']):>7}  "
              f"{_fmt(r['pearson_dry_only']):>7} {_fmt(r['spearman_dry_only']):>7}")


if __name__ == "__main__":
    run()

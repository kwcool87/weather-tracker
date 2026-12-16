"""
weighting_predictors.py — evaluate forecast-time predictors of
model-selection skill.

Directive (latest turn, #4): "Develop continuous, physically informed
model weighting rather than relying exclusively on hard model-selection
rules. Evaluate forecast-time CAPE, PWAT, predicted precipitation
intensity, ensemble spread, storm characteristics and forecast lead
as predictors."

Approach: for each matched (station, init, target_date) with
HRRR + GEFS + observed precipitation, compute predictors and
measure Spearman rank-correlations with:
  - |err_HRRR| : how wrong is HRRR?
  - |err_GEFS| : how wrong is GEFS?
  - sgn(|err_HRRR| - |err_GEFS|) : positive when HRRR is worse
                                    (= GEFS wins), negative when GEFS
                                    is worse (= HRRR wins).

A strong correlation between a predictor X and (|err_HRRR|-|err_GEFS|)
means X is a USEFUL model-selection signal — large X → choose one
model, small X → choose the other.

Predictors evaluated:
  - CAPE_srf  (at issuance, surface CAPE from HRRR)
  - PWAT_atm  (at issuance, column-integrated water vapor)
  - lead_h    (target midpoint minus init time)
  - max_pred  (max of HRRR and GEFS predicted amount → "intensity")
  - spread    (GEFS ensemble standard deviation)
  - disagr    (|HRRR - GEFS| → forecast disagreement)
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from backtest.archive_loader import load_archive, load_observations
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
)
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.data_partitions import partition_of_month

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "weighting_predictors_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")

ALL_MEMBERS = ["gec00"] + [f"gep{i:02d}" for i in range(1, 31)]


def _spearman(x: list[float], y: list[float]) -> float | None:
    """Rank correlation, no scipy. Simple average ranking."""
    n = len(x)
    if n < 3:
        return None
    def _ranks(v):
        pairs = sorted(enumerate(v), key=lambda p: p[1])
        ranks = [0.0] * len(v)
        i = 0
        while i < len(pairs):
            j = i
            while j + 1 < len(pairs) and pairs[j + 1][1] == pairs[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[pairs[k][0]] = avg_rank
            i = j + 1
        return ranks
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((rx[i]-mx)*(ry[i]-my) for i in range(n))
    denx = math.sqrt(sum((v-mx)**2 for v in rx))
    deny = math.sqrt(sum((v-my)**2 for v in ry))
    if denx == 0 or deny == 0:
        return None
    return num / (denx * deny)


def _hrrr_point_at_init(station: str, init_iso: str,
                         variable: str,
                         hrrr_rows: list[dict]) -> float | None:
    """Value of HRRR variable at init time (fxx=0 if present, else fxx=1)."""
    for fxx_try in (0, 1):
        for r in hrrr_rows:
            if (r["station_id"] == station
                and r["init_datetime"] == init_iso
                and r["variable"] == variable
                and r["fxx"] == fxx_try):
                return float(r["value"])
    return None


def run():
    # Load archives
    hrrr_precip_rows = [r for r in load_archive("hrrr")
                         if r.get("variable") == "APCP_srf"]
    hrrr_cape_rows = [r for r in load_archive("hrrr")
                       if r.get("variable") == "CAPE_srf"]
    hrrr_pwat_rows = [r for r in load_archive("hrrr")
                       if r.get("variable") == "PWAT_atm"]
    hrrr_daily = daily_apcp_in_per_model(hrrr_precip_rows, "hrrr")
    print(f"[predictors] HRRR CAPE rows: {len(hrrr_cape_rows)}, "
          f"PWAT rows: {len(hrrr_pwat_rows)}")

    recs_by_member = {}
    for mid in ALL_MEMBERS:
        rs = [r for r in load_archive(f"gefs_{mid}")
              if r.get("variable") == "APCP_srf"]
        if rs:
            recs_by_member[mid] = rs
    ens = ensemble_statistics(_daily_accum_per_init_member(recs_by_member))
    obs = load_observations()

    # Build sample with all predictors
    rows: list[dict] = []
    for (station, init_iso), by_day_hrrr in hrrr_daily.items():
        init_dt = datetime.fromisoformat(init_iso)
        for td, bucket in by_day_hrrr.items():
            if bucket["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            # Only lead-0 (same-day) forecasts
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            if td != init_local:
                continue
            hrrr_amt = bucket["accum_in"]
            # GEFS
            gefs_stats = ens.get((station, init_iso), {}).get(td)
            if not gefs_stats:
                continue
            gefs_amt = gefs_stats["ens_mean"]
            gefs_spread = gefs_stats["ens_stdev"]
            # Observed
            observed = obs.get(station, {}).get(td, {}).get("precip_in")
            if observed is None:
                continue
            cape = _hrrr_point_at_init(station, init_iso, "CAPE_srf", hrrr_cape_rows)
            pwat = _hrrr_point_at_init(station, init_iso, "PWAT_atm", hrrr_pwat_rows)
            lead_h = (datetime.fromisoformat(td + "T12:00:00+00:00")
                       - init_dt).total_seconds() / 3600
            rows.append({
                "station": station,
                "init_iso": init_iso,
                "td": td,
                "hrrr_amt": hrrr_amt,
                "gefs_amt": gefs_amt,
                "observed": float(observed),
                "cape": cape,
                "pwat": pwat,
                "lead_h": lead_h,
                "max_pred": max(hrrr_amt, gefs_amt),
                "spread": gefs_spread,
                "disagr": abs(hrrr_amt - gefs_amt),
                "err_hrrr": hrrr_amt - float(observed),
                "err_gefs": gefs_amt - float(observed),
                "partition": partition_of_month(td[:7]),
            })
    print(f"[predictors] matched rows: {len(rows)}")

    def _summarise(sub_rows):
        if len(sub_rows) < 10:
            return {"n": len(sub_rows)}
        n = len(sub_rows)
        PREDICTORS = ("cape", "pwat", "lead_h", "max_pred",
                       "spread", "disagr")
        out: dict = {"n": n, "predictor_correlations": {}}
        abs_err_hrrr = [abs(r["err_hrrr"]) for r in sub_rows]
        abs_err_gefs = [abs(r["err_gefs"]) for r in sub_rows]
        delta_err = [abs(r["err_hrrr"]) - abs(r["err_gefs"]) for r in sub_rows]
        for pred in PREDICTORS:
            vals = [r.get(pred) for r in sub_rows]
            if any(v is None for v in vals):
                continue
            out["predictor_correlations"][pred] = {
                "with_abs_err_hrrr": round(_spearman(vals, abs_err_hrrr), 3) if _spearman(vals, abs_err_hrrr) is not None else None,
                "with_abs_err_gefs": round(_spearman(vals, abs_err_gefs), 3) if _spearman(vals, abs_err_gefs) is not None else None,
                "with_err_diff_hrrr_minus_gefs": round(_spearman(vals, delta_err), 3) if _spearman(vals, delta_err) is not None else None,
                "n_valid": len(vals),
            }
        out["mean_abs_err_hrrr"] = round(mean(abs_err_hrrr), 4)
        out["mean_abs_err_gefs"] = round(mean(abs_err_gefs), 4)
        return out

    partition_sets = defaultdict(list)
    for r in rows:
        partition_sets[r["partition"]].append(r)
    partition_sets["POOLED"] = rows

    out: dict = {"partitions": {}}
    for part, part_rows in partition_sets.items():
        out["partitions"][part] = _summarise(part_rows)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[predictors] wrote {OUT_JSON.relative_to(ROOT)}")

    for part in ("DEV_fall2026", "VAL", "POOLED"):
        if part not in out["partitions"]:
            continue
        s = out["partitions"][part]
        if s["n"] < 10:
            print(f"\n=== {part}: n={s['n']} (too small) ===")
            continue
        print(f"\n=== {part} (n={s['n']}, "
              f"MAE_HRRR={s['mean_abs_err_hrrr']}, "
              f"MAE_GEFS={s['mean_abs_err_gefs']}) ===")
        print(f"{'Predictor':<12} {'r(|err_HRRR|)':>13} {'r(|err_GEFS|)':>13} "
              f"{'r(ΔHRRR-GEFS)':>14}")
        for pred, c in s["predictor_correlations"].items():
            print(f"  {pred:<10} {str(c['with_abs_err_hrrr']):>13} "
                  f"{str(c['with_abs_err_gefs']):>13} "
                  f"{str(c['with_err_diff_hrrr_minus_gefs']):>14}")


if __name__ == "__main__":
    run()

"""
pooled_two_stage.py — regional (pooled) training of the two-stage
precipitation model, tested against per-station training.

Same math as backtest.two_stage_precip (logistic Stage-1 +
log-linear Stage-2), but at each issuance the training set is the
UNION of every station's earlier same-lead pairs — equivalent to the
regional-pooled bias temperature variant from PR #21, adapted to
precipitation.

Research question (from directive §2 and §9):
  Does pooling information across stations improve precipitation
  skill compared with calibrating each station independently?

For TEMPERATURE: regional pooling helped at SPI (where local training
was noisy) but was slightly worse than local at CMH/DAY/IND where
local training is adequate. The analogous question for precipitation
matters more because wet-day counts are small (16-21 per station over
74 days) and Stage-1 logistic can be unstable at low N.

Writes backtest/pooled_two_stage_summary.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.two_stage_precip import (
    _features, fit_logistic, fit_log_amount,
    predict_p_wet, predict_amount_given_wet, compound_forecast,
)
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi, brier, THRESHOLD_TRACE,
)
from backtest.precip_harness import daily_apcp_in, MIN_COVERAGE_HOURS
from backtest.archive_loader import load_archive, load_observations
from backtest.two_stage_driver import _station_rows_for_leadzero

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "pooled_two_stage_summary.json"
ET = ZoneInfo("America/Indiana/Indianapolis")


def walk_forward_pooled(all_station_rows: dict[str, list[dict]],
                         all_station_obs: dict[str, dict],
                         threshold: float = THRESHOLD_TRACE,
                         min_train_n: int = 30):
    """
    all_station_rows:  {station: [{target_date, forecast_in}, ...]}
    all_station_obs:   {station: {target_date: {precip_in, ...}}}

    For every (station, target_date) pair in sorted-by-date order,
    assemble training from EVERY station's earlier pairs (regional
    pool), fit Stage-1/Stage-2, apply.

    Returns [{station, target_date, raw, p_wet, amount_given_wet,
              compound, observed, n_train_pool, n_train_wet_pool}, ...]
    """
    # Flatten to (target_date, station, forecast, observed), sorted
    pairs = []
    for s, rows in all_station_rows.items():
        for r in rows:
            tgt = r.get("target_date")
            f = r.get("forecast_in")
            o = (all_station_obs.get(s, {}).get(tgt) or {}).get("precip_in")
            if tgt is None or f is None or o is None:
                continue
            pairs.append((tgt, s, f, o))
    pairs.sort()

    out = []
    for i, (tgt, station, f, o) in enumerate(pairs):
        # Training = every row at an EARLIER target_date, across all stations
        training = [p for p in pairs[:i] if p[0] < tgt]
        if len(training) < min_train_n:
            continue
        X1 = [_features(tf, td) for (td, _, tf, _) in training]
        y1 = [1 if to > threshold else 0 for (_, _, _, to) in training]
        if sum(y1) in (0, len(y1)):
            continue
        beta1 = fit_logistic(X1, y1)

        wet_pairs = [p for p in training if p[3] > threshold]
        if len(wet_pairs) < 8:
            beta2 = None
        else:
            X2 = [_features(tf, td) for (td, _, tf, _) in wet_pairs]
            y2 = [to for (_, _, _, to) in wet_pairs]
            beta2 = fit_log_amount(X2, y2)

        p_wet = predict_p_wet(beta1, f, tgt)
        amt_wet = predict_amount_given_wet(beta2, f, tgt) if beta2 else None
        compound = compound_forecast(p_wet, amt_wet)

        out.append({
            "station":              station,
            "target_date":          tgt,
            "raw_forecast_in":      f,
            "observed_in":          o,
            "p_wet":                round(p_wet, 4) if p_wet is not None else None,
            "amount_given_wet":     round(amt_wet, 4) if amt_wet is not None else None,
            "compound_forecast_in": round(compound, 4) if compound is not None else None,
            "n_train_pool":         len(training),
            "n_train_wet_pool":     len(wet_pairs),
        })
    return out


def run():
    archive = [r for r in load_archive("hrrr") if r.get("variable") == "APCP_srf"]
    daily = daily_apcp_in(archive)
    obs = load_observations()
    stations = sorted(set(r["station_id"] for r in archive) & set(obs.keys()))

    rows_by_station = {}
    for st in stations:
        rows_by_station[st] = _station_rows_for_leadzero(daily, st)

    scored = walk_forward_pooled(rows_by_station, obs)

    # Score pooled Stage-1 Brier per station
    per_station = defaultdict(list)
    for r in scored:
        per_station[r["station"]].append(r)

    summary = {}
    for st, rs in per_station.items():
        if len(rs) < 15:
            continue
        p_wets = [r["p_wet"] for r in rs if r["p_wet"] is not None]
        obs_wet = [1.0 if r["observed_in"] > THRESHOLD_TRACE else 0.0
                   for r in rs if r["p_wet"] is not None]
        compounds = [r["compound_forecast_in"] for r in rs
                      if r["compound_forecast_in"] is not None]
        obs_for_compound = [r["observed_in"] for r in rs
                              if r["compound_forecast_in"] is not None]
        summary[st] = {
            "n":            len(rs),
            "pooled_stage1_brier": round(brier(p_wets, obs_wet), 4) if p_wets else None,
            "pooled_compound_mae": round(mae(compounds, obs_for_compound), 4) if compounds else None,
            "n_train_pool_final": rs[-1].get("n_train_pool") if rs else None,
        }

    # Load per-station Stage-1 Brier for comparison
    per_station_sum_path = ROOT / "backtest" / "two_stage_summary.json"
    per_station_sum = json.loads(per_station_sum_path.read_text()) if per_station_sum_path.exists() else {}
    ps_summary = per_station_sum.get("summary", {})

    out = {
        "summary":        summary,
        "per_station_ref": ps_summary,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    print(f"\n=== Pooled vs per-station two-stage Stage-1 Brier ===\n")
    print(f"{'Station':<6} {'per-st':>10} {'pooled':>10} {'Δ':>9} {'N pool':>8}")
    print("-" * 50)
    for station in sorted(summary.keys()):
        pooled = summary[station]["pooled_stage1_brier"]
        per = ps_summary.get(station, {}).get("two_stage", {}).get("stage1_brier")
        delta = (pooled - per) if (pooled is not None and per is not None) else None
        print(f"{station:<6} "
              f"{(per if per is not None else '—'):>10} "
              f"{(pooled if pooled is not None else '—'):>10} "
              f"{(f'{delta:+.4f}' if delta is not None else '—'):>9} "
              f"{summary[station]['n_train_pool_final']:>8}")


if __name__ == "__main__":
    run()

"""
covariance_blend.py — model-error covariance-aware weighting for
precipitation.

The classical BLUE (best linear unbiased estimator) solution for blending
multiple forecasts is:
    w = inv(Sigma) 1 / (1' inv(Sigma) 1)
where Sigma is the forecast-error covariance matrix. For uncorrelated
errors this reduces to inverse-variance weighting; for correlated errors
(which HRRR+GFS are — they see the same atmospheric state), the optimal
weights can downweight correlated models.

Procedure:
  Walk-forward per station:
  1. From training (station, target_date) rows where ALL THREE models
     (HRRR, GFS, GEFS mean) have lead-0 forecasts, compute the 3x3
     signed-error covariance matrix.
  2. Solve BLUE weights.
  3. Apply to the current day's three forecasts.
  4. Score against raw and equal_blend_3 and GEFS mean alone.

MIN_TRAIN_N = 20; shrinkage applied by regularising Sigma by + lambda * I
to prevent singular matrices on small training.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS
from backtest.precip_metrics import (
    mae, bias, contingency_table, csi, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "covariance_blend_summary.json"
ROWS_LOG     = ROOT / "backtest" / "covariance_blend_rows.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

MIN_TRAIN_N = 20
RIDGE_LAMBDA = 0.001  # covariance regularisation (inches^2)


def _invert_3x3(m: list[list[float]]) -> list[list[float]]:
    """Closed-form 3x3 inverse. Returns None if singular."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = (a * (e * i - f * h)
           - b * (d * i - f * g)
           + c * (d * h - e * g))
    if abs(det) < 1e-18:
        return None
    inv_det = 1.0 / det
    return [
        [(e * i - f * h) * inv_det,
         -(b * i - c * h) * inv_det,
         (b * f - c * e) * inv_det],
        [-(d * i - f * g) * inv_det,
         (a * i - c * g) * inv_det,
         -(a * f - c * d) * inv_det],
        [(d * h - e * g) * inv_det,
         -(a * h - b * g) * inv_det,
         (a * e - b * d) * inv_det],
    ]


def _blue_weights(cov: list[list[float]]) -> list[float] | None:
    """Return BLUE weights w = inv(Sigma) 1 / (1' inv(Sigma) 1)."""
    inv = _invert_3x3(cov)
    if inv is None:
        return None
    row_sums = [sum(row) for row in inv]
    total = sum(row_sums)
    if abs(total) < 1e-12:
        return None
    return [rs / total for rs in row_sums]


def _covariance(errs: list[list[float]], lmbda: float = RIDGE_LAMBDA) -> list[list[float]]:
    """3x3 sample covariance with +lmbda*I ridge regularisation."""
    n = len(errs)
    means = [sum(row[k] for row in errs) / n for k in range(3)]
    cov = [[0.0] * 3 for _ in range(3)]
    for row in errs:
        for a in range(3):
            for b in range(3):
                cov[a][b] += (row[a] - means[a]) * (row[b] - means[b])
    for a in range(3):
        for b in range(3):
            cov[a][b] /= (n - 1) if n > 1 else 1
    for i in range(3):
        cov[i][i] += lmbda
    return cov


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


def _score(preds, obs):
    tt = contingency_table(preds, obs, THRESHOLD_TRACE)
    return {
        "n":   len(preds),
        "mae": round(mae(preds, obs), 4),
        "bias": round(bias(preds, obs), 4),
        "csi_trace": round(csi(tt), 3),
    }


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
        if len(common) < MIN_TRAIN_N + 10:
            continue

        preds = {"hrrr": [], "gfs": [], "gefs_mean": [],
                 "equal_blend": [], "cov_blend": []}
        actual = []
        weights_log = []

        # Running training errors
        train_errors: list[list[float]] = []  # [[e_hrrr, e_gfs, e_gefs], ...]

        for i, d in enumerate(common):
            h = fx["hrrr"][d]; g = fx["gfs"][d]; m = fx["gefs_mean"][d]
            o = obs[station][d]["precip_in"]

            if i < MIN_TRAIN_N:
                train_errors.append([h - o, g - o, m - o])
                continue

            # Compute covariance and BLUE weights from training
            cov = _covariance(train_errors)
            w = _blue_weights(cov)
            if w is None:
                w = [1/3, 1/3, 1/3]

            equal = (h + g + m) / 3.0
            cov_pred = w[0] * h + w[1] * g + w[2] * m

            preds["hrrr"].append(h)
            preds["gfs"].append(g)
            preds["gefs_mean"].append(m)
            preds["equal_blend"].append(equal)
            preds["cov_blend"].append(cov_pred)
            actual.append(o)
            weights_log.append({"d": d, "w_hrrr": round(w[0], 3),
                                 "w_gfs": round(w[1], 3), "w_gefs": round(w[2], 3)})

            all_rows.append({
                "station": station, "target_date": d,
                "n_train": i,
                "hrrr": h, "gfs": g, "gefs_mean": m, "observed": o,
                "cov_pred": round(cov_pred, 4),
                "weights": {"hrrr": round(w[0], 4), "gfs": round(w[1], 4),
                             "gefs_mean": round(w[2], 4)},
            })

            train_errors.append([h - o, g - o, m - o])

        if len(actual) < 10:
            continue

        per_station[station] = {
            "n_eval":       len(actual),
            "weight_mean":  {
                "hrrr":      round(mean(w["w_hrrr"]      for w in weights_log), 3),
                "gfs":       round(mean(w["w_gfs"]       for w in weights_log), 3),
                "gefs_mean": round(mean(w["w_gefs"]      for w in weights_log), 3),
            },
        }
        for name, p in preds.items():
            per_station[station][name] = _score(p, actual)

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== BLUE covariance-weighted precip blend (HRRR+GFS+GEFS) ===\n")
    print(f"{'Station':<8} {'N':>4} {'Variant':<15} {'MAE':>7} {'CSI':>5}  "
          f"{'Weight':<30}")
    print("-" * 75)
    for st in sorted(per_station.keys()):
        rec = per_station[st]
        wm = rec["weight_mean"]
        wstr = f"h={wm['hrrr']} g={wm['gfs']} e={wm['gefs_mean']}"
        for name in ("hrrr", "gfs", "gefs_mean", "equal_blend", "cov_blend"):
            v = rec[name]
            tag = wstr if name == "cov_blend" else ""
            print(f"{st:<8} {v['n']:>4} {name:<15} {v['mae']:>7.4f} "
                  f"{v['csi_trace']:>5.2f}  {tag}")
        print()


if __name__ == "__main__":
    run()

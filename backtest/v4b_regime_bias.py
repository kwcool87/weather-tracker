"""
v4b_regime_bias.py — regime-specific bias correction for HRRR daily
precipitation, stratified by forecast-time atmospheric regime.

Driven by the atmospheric_predictors finding that CAPE and PWAT at
forecast issuance explain a meaningful share of HRRR precip error
variance. Hypothesis: a single mean-bias correction (V1b-equivalent)
is suboptimal because the bias may differ between stable/dry and
unstable/moist atmospheres.

Procedure:
  For each (station, target_date=d) in walk-forward order:
    1. Classify d's forecast regime using HRRR's own forecast-time
       PWAT_mean_day:
         low  = PWAT < tercile cutoff
         mid  = PWAT ∈ [T33, T67)
         high = PWAT ≥ T67
    2. Training set: ALL days before d, split by regime label.
    3. Compute per-regime mean bias (forecast - observed) from training.
    4. Apply d's regime's bias.
    5. Score against raw and V1b (unconditional).

Variants scored on identical matched samples:
  hrrr_raw      — no correction
  v1b_unconditional — single mean bias over all training days
  v4b_pwat_regime   — stratified bias (3 PWAT buckets)
  v4b_cape_regime   — stratified bias (3 CAPE buckets)
  v4b_pwat_cape     — stratified by both, 3 × 3 = 9 buckets (may overfit
                      on 54-day training population)

Min sample per regime bucket: 5 training observations, else fall back
to V1b bias.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from backtest.archive_loader import load_archive, load_observations
from backtest.precip_atmo_predictors import _daily_atmo_stats
from backtest.precip_harness import daily_apcp_in, MIN_COVERAGE_HOURS, THRESHOLD_TRACE
from backtest.precip_metrics import (
    mae, bias, contingency_table, pod, far, csi,
    THRESHOLD_MODERATE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "v4b_regime_summary.json"
ROWS_LOG     = ROOT / "backtest" / "v4b_regime_rows.jsonl"

MIN_UNCONDITIONAL_N = 20
MIN_REGIME_N = 5


def _tercile_cuts(values: list[float]) -> tuple[float, float]:
    """Return (lower tercile, upper tercile) of values."""
    if not values:
        return (0.0, 0.0)
    sv = sorted(values)
    n = len(sv)
    t33 = sv[int(n * 0.33)]
    t67 = sv[int(n * 0.67)]
    return (t33, t67)


def _classify(value: float, t33: float, t67: float) -> str:
    if value < t33:
        return "low"
    if value < t67:
        return "mid"
    return "high"


def _score_variant(preds: list[float], obs: list[float]) -> dict:
    tt_trace = contingency_table(preds, obs, THRESHOLD_TRACE)
    tt_mod   = contingency_table(preds, obs, THRESHOLD_MODERATE)
    return {
        "mae":  round(mae(preds, obs),  4),
        "bias": round(bias(preds, obs), 4),
        "pod_trace":    round(pod(tt_trace), 3),
        "far_trace":    round(far(tt_trace), 3),
        "csi_trace":    round(csi(tt_trace), 3),
        "pod_moderate": round(pod(tt_mod),   3),
        "far_moderate": round(far(tt_mod),   3),
        "csi_moderate": round(csi(tt_mod),   3),
    }


def run():
    archive = load_archive("hrrr")
    atmo = _daily_atmo_stats(archive)
    daily = daily_apcp_in([r for r in archive if r.get("variable") == "APCP_srf"])
    obs = load_observations()

    all_rows: list[dict] = []
    per_station: dict = {}

    for station in sorted(obs.keys()):
        station_obs = obs[station]
        # Build (target_date, forecast_in, observed_in, pwat, cape) in chrono order
        chrono: list[dict] = []
        from datetime import datetime
        from zoneinfo import ZoneInfo
        ET = ZoneInfo("America/Indiana/Indianapolis")
        for (st, init_iso), by_day in daily.items():
            if st != station:
                continue
            init_dt = datetime.fromisoformat(init_iso)
            init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
            bucket = by_day.get(init_local)
            if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
                continue
            o_rec = station_obs.get(init_local)
            if not o_rec or o_rec.get("precip_in") is None:
                continue
            atmo_rec = atmo.get((station, init_iso), {}).get(init_local)
            if not atmo_rec or atmo_rec.get("pwat_mean") is None or atmo_rec.get("cape_max") is None:
                continue
            chrono.append({
                "target_date": init_local,
                "forecast_in": bucket["accum_in"],
                "observed_in": o_rec["precip_in"],
                "pwat":        atmo_rec["pwat_mean"],
                "cape":        atmo_rec["cape_max"],
            })
        chrono.sort(key=lambda r: r["target_date"])
        if len(chrono) < MIN_UNCONDITIONAL_N + 10:
            continue

        # Compute tercile cutoffs ONCE on the first MIN_UNCONDITIONAL_N
        # days (frozen thresholds — do NOT update as walk-forward progresses,
        # to avoid future leakage via threshold drift).
        early_pwat = sorted(r["pwat"] for r in chrono[:MIN_UNCONDITIONAL_N])
        early_cape = sorted(r["cape"] for r in chrono[:MIN_UNCONDITIONAL_N])
        pwat_cuts = _tercile_cuts(early_pwat)
        cape_cuts = _tercile_cuts(early_cape)

        preds = {
            "hrrr_raw": [], "v1b": [], "v4b_pwat": [], "v4b_cape": [],
            "v4b_pwat_cape": [],
        }
        actual: list[float] = []
        rows: list[dict] = []

        for i, r in enumerate(chrono):
            if i < MIN_UNCONDITIONAL_N:
                continue

            # Training set = chrono[:i]
            train = chrono[:i]
            raw_preds_train = [t["forecast_in"] for t in train]
            observed_train  = [t["observed_in"] for t in train]
            biases_train    = [t["forecast_in"] - t["observed_in"] for t in train]

            # V1b: unconditional mean bias
            b_uncond = mean(biases_train)

            # V4b PWAT regime
            cur_pwat_label = _classify(r["pwat"], *pwat_cuts)
            by_pwat = defaultdict(list)
            for t in train:
                by_pwat[_classify(t["pwat"], *pwat_cuts)].append(t["forecast_in"] - t["observed_in"])
            if len(by_pwat.get(cur_pwat_label, [])) >= MIN_REGIME_N:
                b_pwat = mean(by_pwat[cur_pwat_label])
            else:
                b_pwat = b_uncond

            # V4b CAPE regime
            cur_cape_label = _classify(r["cape"], *cape_cuts)
            by_cape = defaultdict(list)
            for t in train:
                by_cape[_classify(t["cape"], *cape_cuts)].append(t["forecast_in"] - t["observed_in"])
            if len(by_cape.get(cur_cape_label, [])) >= MIN_REGIME_N:
                b_cape = mean(by_cape[cur_cape_label])
            else:
                b_cape = b_uncond

            # V4b PWAT × CAPE (9 buckets)
            key_cur = (cur_pwat_label, cur_cape_label)
            by_both = defaultdict(list)
            for t in train:
                key_t = (_classify(t["pwat"], *pwat_cuts),
                         _classify(t["cape"], *cape_cuts))
                by_both[key_t].append(t["forecast_in"] - t["observed_in"])
            if len(by_both.get(key_cur, [])) >= MIN_REGIME_N:
                b_both = mean(by_both[key_cur])
            else:
                b_both = b_uncond

            raw = r["forecast_in"]
            p_v1b      = max(0.0, raw - b_uncond)
            p_v4b_pwat = max(0.0, raw - b_pwat)
            p_v4b_cape = max(0.0, raw - b_cape)
            p_v4b_both = max(0.0, raw - b_both)

            preds["hrrr_raw"].append(raw)
            preds["v1b"].append(p_v1b)
            preds["v4b_pwat"].append(p_v4b_pwat)
            preds["v4b_cape"].append(p_v4b_cape)
            preds["v4b_pwat_cape"].append(p_v4b_both)
            actual.append(r["observed_in"])

            rows.append({
                "station": station, "target_date": r["target_date"],
                "n_train": i,
                "forecast_in": round(raw, 4),
                "observed_in": r["observed_in"],
                "pwat_label":  cur_pwat_label,
                "cape_label":  cur_cape_label,
                "bias_uncond": round(b_uncond, 4),
                "bias_pwat":   round(b_pwat, 4),
                "bias_cape":   round(b_cape, 4),
                "bias_both":   round(b_both, 4),
                "v1b":         round(p_v1b, 4),
                "v4b_pwat":    round(p_v4b_pwat, 4),
                "v4b_cape":    round(p_v4b_cape, 4),
                "v4b_both":    round(p_v4b_both, 4),
            })

        all_rows.extend(rows)
        if len(actual) < 10:
            continue

        per_station[station] = {
            "n": len(actual),
            "pwat_cuts": {"t33": round(pwat_cuts[0], 2), "t67": round(pwat_cuts[1], 2)},
            "cape_cuts": {"t33": round(cape_cuts[0], 2), "t67": round(cape_cuts[1], 2)},
            "variants": {name: _score_variant(preds[name], actual) for name in preds},
        }

    with open(ROWS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "stations": sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== V4b regime-specific bias correction vs V1b unconditional ===\n")
    print(f"{'Station':<8} {'N':>4} {'Variant':<16} {'MAE':>7} {'Bias':>8} "
          f"{'CSI_tr':>7}  {'ΔMAE_vs_V1b':>10}")
    print("-" * 70)
    for st in sorted(per_station.keys()):
        r = per_station[st]
        v1b_mae = r["variants"]["v1b"]["mae"]
        for name in ("hrrr_raw", "v1b", "v4b_pwat", "v4b_cape", "v4b_pwat_cape"):
            v = r["variants"][name]
            delta = v["mae"] - v1b_mae
            print(f"{st:<8} {r['n']:>4} {name:<16} {v['mae']:>7.4f} "
                  f"{v['bias']:>+8.4f} {v['csi_trace']:>7.2f}  "
                  f"{delta:>+10.4f}")
        print()


if __name__ == "__main__":
    run()

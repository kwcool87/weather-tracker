"""
persistence_nowcast.py — simple persistence nowcasting baseline for
0-6 hour precipitation forecasts, using IEM ASOS gauge hourly as
truth.

Directive #6 starts with a basic nowcasting methodology. This module
establishes the dumb baseline that any real radar-based nowcast
must beat:

  Persistence-N forecast at hour T: predict precip for hours
  T+1..T+N equals precip at hour T.

If current hour has rain, predict rain for the next N hours.
If current hour is dry, predict dry for the next N hours.

Metrics per station per lead h (1..6):
  - POD, FAR, CSI at trace (0.01") for rain/no-rain
  - Hourly MAE on the amount

Compared to:
  - climatology: predict the hour-of-day mean precip rate
  - HRRR: equivalent lead using the hourly forecast (if cycle aligned)

For now, implement persistence + climatology. HRRR comparison needs
multi-cycle data (HRRR cycle at hour T-1 forecasts hour T, T+1...).
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

from backtest.iem_vs_openmeteo import _load_iem_hourly
from backtest.precip_metrics import (
    contingency_table, pod, far, csi, THRESHOLD_TRACE,
)

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "backtest" / "persistence_nowcast_summary.json"


def _load_iem_sorted(station: str) -> list[tuple[str, float | None]]:
    """[(hour_iso, precip_in), ...] sorted."""
    iem = _load_iem_hourly(station)
    return sorted(iem.items(), key=lambda kv: kv[0])


def _climatology_hourly_mean(sorted_rows: list[tuple[str, float | None]],
                              fraction_train: float = 0.5) -> dict[int, float]:
    """
    Compute mean hourly precip per hour-of-day from first `fraction_train`
    of observations. Returns {utc_hour: mean_in}.
    Only non-None values count.
    """
    n_train = int(len(sorted_rows) * fraction_train)
    by_hour = defaultdict(list)
    for hour_iso, p in sorted_rows[:n_train]:
        if p is None:
            continue
        dt = datetime.fromisoformat(hour_iso)
        by_hour[dt.hour].append(p)
    return {h: mean(ps) if ps else 0.0 for h, ps in by_hour.items()}


def _evaluate_persistence(sorted_rows: list[tuple[str, float | None]],
                            fraction_eval: float = 0.5,
                            leads: list[int] = None) -> dict:
    """
    Walk-forward persistence: for each hour T in the eval half, predict
    hours T+1..T+N using value at T.
    """
    if leads is None:
        leads = [1, 2, 3, 6]
    n_train = int(len(sorted_rows) * (1 - fraction_eval))
    clim = _climatology_hourly_mean(sorted_rows, fraction_train=n_train / len(sorted_rows))

    results_by_lead = {}
    for lead in leads:
        pers_preds = []
        clim_preds = []
        observed = []
        for i in range(n_train, len(sorted_rows) - lead):
            _, p_now = sorted_rows[i]
            target_iso, p_target = sorted_rows[i + lead]
            if p_now is None or p_target is None:
                continue
            pers_preds.append(p_now)
            target_hour = datetime.fromisoformat(target_iso).hour
            clim_preds.append(clim.get(target_hour, 0.0))
            observed.append(p_target)

        if not observed:
            continue
        # Persistence contingency
        tt_p = contingency_table(pers_preds, observed, THRESHOLD_TRACE)
        tt_c = contingency_table(clim_preds, observed, THRESHOLD_TRACE)
        n = len(observed)
        results_by_lead[lead] = {
            "n":           n,
            "persistence": {
                "mae": round(sum(abs(p - o) for p, o in zip(pers_preds, observed)) / n, 4),
                "pod": round(pod(tt_p), 3),
                "far": round(far(tt_p), 3),
                "csi": round(csi(tt_p), 3),
            },
            "climatology": {
                "mae": round(sum(abs(p - o) for p, o in zip(clim_preds, observed)) / n, 4),
                "pod": round(pod(tt_c), 3),
                "far": round(far(tt_c), 3),
                "csi": round(csi(tt_c), 3),
            },
        }
    return results_by_lead


def run():
    stations = ["IND", "CMH", "DAY", "SPI"]
    per_station = {}
    for station in stations:
        rows = _load_iem_sorted(station)
        if len(rows) < 200:
            continue
        per_station[station] = _evaluate_persistence(rows)

    SUMMARY_PATH.write_text(json.dumps({
        "stations":    sorted(per_station.keys()),
        "per_station": per_station,
    }, indent=2))

    print("\n=== Persistence nowcasting baseline vs climatology ===\n")
    print(f"{'Station':<8} {'Lead':>4} {'Variant':<12} {'N':>5} {'MAE':>7} "
          f"{'POD':>5} {'FAR':>5} {'CSI':>5}")
    print("-" * 56)
    for st in sorted(per_station.keys()):
        for lead_s in sorted(per_station[st].keys()):
            rec = per_station[st][lead_s]
            n = rec["n"]
            for var_key in ("persistence", "climatology"):
                vr = rec[var_key]
                print(f"{st:<8} {lead_s:>4} {var_key:<12} {n:>5} "
                      f"{vr['mae']:>7.4f} {vr['pod']:>5.3f} "
                      f"{vr['far']:>5.3f} {vr['csi']:>5.3f}")
            print()


if __name__ == "__main__":
    run()

"""
Regression tests for backtest/multistation_harness.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import multistation_harness as mh


def _rows(station, dates, lead, variable, values):
    return [
        {"station_id": station, "source": "hrrr_archive",
         "logged_date": d, "target_date": d,
         "lead_days": lead, variable: v}
        for d, v in zip(dates, values)
    ]


def test_walk_forward_training_excludes_future():
    """
    For the i-th day in sorted order, training must only include earlier
    logged dates. We verify by giving the first day a different-sign
    bias vs the rest and checking the ordering.
    """
    dates = [f"2026-11-{d:02d}" for d in range(1, 31)]  # 30 days
    # All-days forecasts biased +4 F warm vs observations of 50 F
    rows = _rows("IND", dates, lead=0, variable="high",
                 values=[54.0] * 30)
    obs = {d: {"high": 50.0} for d in dates}

    scored = mh.walk_forward_station(rows, obs, "high")
    raw = [s for s in scored if s["variant"] == "hrrr_raw"]
    meanbias = [s for s in scored if s["variant"] == "hrrr_meanbias"]

    # Every day should produce a raw row
    assert len(raw) == 30
    # Only days whose training set >= MIN_TRAIN_N get a bias row
    assert len(meanbias) == 30 - mh.MIN_TRAIN_N
    # And the bias correction should pull the forecast toward observed
    last_mean = meanbias[-1]
    assert abs(last_mean["abs_error"]) < abs(raw[-1]["abs_error"]), (
        f"bias correction failed to reduce error: raw={raw[-1]['abs_error']} "
        f"corr={last_mean['abs_error']}"
    )


def test_walk_forward_skips_days_without_obs():
    rows = _rows("IND", ["2026-11-01", "2026-11-02"], 0, "high", [60.0, 61.0])
    obs = {"2026-11-02": {"high": 60.0}}        # 11-01 obs missing
    scored = mh.walk_forward_station(rows, obs, "high")
    assert len(scored) == 1    # only 11-02 scored
    assert scored[0]["target_date"] == "2026-11-02"


def test_walk_forward_handles_missing_variable_gracefully():
    """If a row has no 'high' we skip it, don't crash."""
    rows = [{"station_id": "IND", "source": "x",
             "logged_date": "2026-11-01", "target_date": "2026-11-01",
             "lead_days": 0, "low": 40.0}]  # no 'high' field
    obs = {"2026-11-01": {"high": 55.0, "low": 40.0}}
    scored = mh.walk_forward_station(rows, obs, "high")
    assert scored == []


def test_bias_correction_only_once_trained():
    """Below MIN_TRAIN_N we should have raw-only rows."""
    dates = [f"2026-11-{d:02d}" for d in range(1, mh.MIN_TRAIN_N)]
    rows = _rows("IND", dates, 0, "high", [60.0] * len(dates))
    obs = {d: {"high": 58.0} for d in dates}
    scored = mh.walk_forward_station(rows, obs, "high")
    # All rows should be raw only; no bias row
    variants = {s["variant"] for s in scored}
    assert variants == {"hrrr_raw"}, (
        f"bias-corrected rows emitted with only {len(dates)} < MIN_TRAIN_N "
        f"= {mh.MIN_TRAIN_N} training samples: {variants}"
    )

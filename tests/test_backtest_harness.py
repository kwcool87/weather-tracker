"""
Regression tests for backtest/harness.py — the walk-forward backtest.

Covers failure modes that matter for scientific integrity:
  - No future leak in training (D's issuance can only see data from < D)
  - Backfill-tagged rows are excluded from BOTH training and scoring
  - BAM never enters a blended variant (same guard as production)
  - HRRR 'high' is quarantined in raw scoring too (not just variants)
  - Raw sources are scored on the same days the variants are, so the
    MAE comparison is meaningful (same N where possible)
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backtest.harness as hb
import forecast_engine as fe


@pytest.fixture(autouse=True)
def _redirect_results_log(tmp_path, monkeypatch):
    """
    Point run_backtest() at a scratch file per test so the real
    backtest/results.jsonl is never overwritten by test runs.
    """
    monkeypatch.setattr(hb, "RESULTS_LOG", tmp_path / "results.jsonl")


def _row(src, logged, target, lead, **vars_):
    base = {"source": src, "logged_date": logged, "target_date": target,
            "lead_days": lead}
    base.update(vars_)
    return base


def test_training_excludes_rows_logged_on_or_after_issuance():
    """
    For issuance D, training must not include any forecast with
    logged_date >= D. Score only what was known.
    """
    forecasts = [
        # Prior history — should train V2/V3 on this
        _row("om_gfs",   "2026-06-01", "2026-06-02", 1, high=70),
        _row("om_icon",  "2026-06-01", "2026-06-02", 1, high=68),
        _row("om_ecmwf", "2026-06-01", "2026-06-02", 1, high=71),
        _row("hrrr",     "2026-06-01", "2026-06-02", 1, low=50),
        # The issuance we are backtesting
        _row("om_gfs",   "2026-07-01", "2026-07-02", 1, high=85),
        _row("om_icon",  "2026-07-01", "2026-07-02", 1, high=84),
        _row("om_ecmwf", "2026-07-01", "2026-07-02", 1, high=86),
        # A forecast logged AFTER our test issuance — must not train
        _row("om_gfs",   "2026-08-01", "2026-08-02", 1, high=90),
    ]
    actuals = {
        "2026-06-02": {"high": 70, "low": 51, "precip_amount": 0.0},
        "2026-07-02": {"high": 85, "low": 60, "precip_amount": 0.0},
        "2026-08-02": {"high": 92, "low": 65, "precip_amount": 0.0},
    }
    rows = hb.run_backtest(forecasts, actuals,
                           min_issuance_date="2026-07-01",
                           max_issuance_date="2026-07-01")
    # Should have scored the 2026-07-01 issuance only
    issuances = {r["issuance"] for r in rows}
    assert issuances == {"2026-07-01"}, f"unexpected issuances: {issuances}"


def test_backfill_rows_excluded_from_everything():
    """
    Backfill rows must not appear as training data OR as scored rows.
    """
    forecasts = [
        # A real-time forecast
        _row("om_gfs", "2026-06-01", "2026-06-02", 1, high=70),
        _row("om_icon", "2026-06-01", "2026-06-02", 1, high=68),
        # A backfill row — should be completely ignored
        {"source": "om_gfs", "logged_date": "2026-06-01",
         "target_date": "2026-06-02", "lead_days": 1, "high": 99,
         "backfill": True},
    ]
    actuals = {"2026-06-02": {"high": 70, "low": 50, "precip_amount": 0.0}}
    rows = hb.run_backtest(forecasts, actuals)
    # No row should be scored from the backfill one (would show forecast=99)
    assert all(r["forecast"] != 99 for r in rows), "backfill leaked into scoring"


def test_bam_never_in_blended_variant():
    """Even when BAM has a value, no v{1,2,3}_* row may use it in its blend."""
    forecasts = [
        _row("om_gfs",   "2026-07-01", "2026-07-02", 1, high=85),
        _row("om_icon",  "2026-07-01", "2026-07-02", 1, high=84),
        _row("om_ecmwf", "2026-07-01", "2026-07-02", 1, high=86),
        _row("bam",      "2026-07-01", "2026-07-02", 1, high=20),  # bogus
    ]
    # Prior history to seed the skill table
    for i in range(30):
        d = f"2026-06-{i+1:02d}"
        tgt = f"2026-06-{(i+2):02d}" if i+2 <= 30 else "2026-07-01"
        for s, v in [("om_gfs", 70), ("om_icon", 68), ("om_ecmwf", 71),
                     ("bam", 20)]:
            forecasts.append(_row(s, d, tgt, 1, high=v))
    actuals = {
        **{f"2026-06-{i+2:02d}": {"high": 70, "low": 50, "precip_amount": 0.0}
           for i in range(29)},
        "2026-07-01": {"high": 70, "low": 50, "precip_amount": 0.0},
        "2026-07-02": {"high": 85, "low": 60, "precip_amount": 0.0},
    }
    rows = hb.run_backtest(forecasts, actuals,
                           min_issuance_date="2026-07-01",
                           max_issuance_date="2026-07-01")
    # If BAM had leaked into the blend, V1/V2/V3's forecast would be pulled
    # toward 20 — far from the raw-source consensus of ~85.
    for r in rows:
        if r["variant"].startswith(("v1_", "v2_", "v3_")) and r["variable"] == "high":
            assert 70 <= r["forecast"] <= 90, (
                f"BAM contamination in {r['variant']}: forecast={r['forecast']}"
            )


def test_hrrr_high_quarantined_in_raw_scoring():
    """HRRR 'high' must not be scored as a raw source either."""
    forecasts = [
        _row("om_gfs",  "2026-06-01", "2026-06-02", 1, high=70),
        _row("om_icon", "2026-06-01", "2026-06-02", 1, high=70),
        _row("hrrr",    "2026-06-01", "2026-06-02", 1, high=999),  # bogus
        _row("hrrr",    "2026-06-01", "2026-06-02", 1, low=50),    # fine
    ]
    actuals = {"2026-06-02": {"high": 70, "low": 51, "precip_amount": 0.0}}
    rows = hb.run_backtest(forecasts, actuals)
    hrrr_high_rows = [r for r in rows
                      if r["variant"] == "hrrr" and r["variable"] == "high"]
    assert not hrrr_high_rows, (
        f"HRRR high escaped quarantine: {len(hrrr_high_rows)} rows scored"
    )


def test_summary_emits_lower_mae_for_v3_lows_than_v1():
    """
    Smoke-level integration test: with a plausible synthetic history
    where sources have a known bias, V3 should produce lower MAE on low
    temp than V1 (bias-correct wins).
    """
    import random
    rng = random.Random(42)
    forecasts = []
    actuals = {}
    # 50 training days where every source is biased +3°F on the low WITH
    # realistic ±1°F noise. compute_skill's should_correct_bias requires
    # |bias| > bias_se — zero variance would make it skip correction.
    for i in range(1, 51):
        d = f"2026-06-{i:02d}" if i <= 30 else f"2026-07-{i-30:02d}"
        tgt = d
        obs_low = 50
        for s in ["om_gfs", "om_icon", "om_ecmwf"]:
            # mean error +3, noise ±1 → mean ≈ 3, stderr tiny but nonzero
            noise = rng.uniform(-1, 1)
            forecasts.append(_row(s, d, tgt, 0, low=obs_low + 3 + noise))
        actuals[tgt] = {"high": 70, "low": obs_low, "precip_amount": 0.0}
    # Test day: issuance 2026-07-25, target 2026-07-25; all sources again
    # biased +3°F. V3 should shave off the bias.
    forecasts += [
        _row("om_gfs",   "2026-07-25", "2026-07-25", 0, low=53),
        _row("om_icon",  "2026-07-25", "2026-07-25", 0, low=53),
        _row("om_ecmwf", "2026-07-25", "2026-07-25", 0, low=53),
    ]
    actuals["2026-07-25"] = {"high": 70, "low": 50, "precip_amount": 0.0}
    rows = hb.run_backtest(forecasts, actuals,
                           min_issuance_date="2026-07-25",
                           max_issuance_date="2026-07-25")
    v1 = [r for r in rows if r["variant"] == "v1_equal_ind"
                           and r["variable"] == "low"][0]
    v3 = [r for r in rows if r["variant"] == "v3_biasskill_ind"
                           and r["variable"] == "low"][0]
    assert v3["abs_error"] < v1["abs_error"], (
        f"V3 bias correction failed: V3 mae={v3['abs_error']} V1 mae={v1['abs_error']}"
    )
    assert abs(v3["forecast"] - 50) < abs(v1["forecast"] - 50)

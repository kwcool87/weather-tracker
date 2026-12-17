"""Regression tests for backtest/matched_benchmark.py."""
from __future__ import annotations

import pytest

from backtest.matched_benchmark import (
    _target_date_of,
    _build_pop,
    _mae,
    _bias,
    _subset_by_intensity,
    _bootstrap_paired_mae_ci,
    SOURCE_TIERS,
    INTENSITY_BINS,
    WET_EVENT_THRESHOLD_IN,
)


def test_target_date_of_lead_0():
    assert _target_date_of("2026-11-01", 0) == "2026-11-01"


def test_target_date_of_lead_7():
    assert _target_date_of("2026-11-01", 7) == "2026-11-08"


def test_target_date_of_invalid_returns_none():
    assert _target_date_of("not-a-date", 0) is None


def test_build_pop_requires_all_sources():
    """If bam is missing on a date, it's excluded even if hrrr is present."""
    forecasts = [
        {"source": "bam",  "logged_date": "2026-11-01", "lead_days": 0,
          "precip_amount": 0.1},
        {"source": "hrrr", "logged_date": "2026-11-01", "lead_days": 0,
          "precip_amount": 0.15},
        # Nov 2: bam only
        {"source": "bam",  "logged_date": "2026-11-02", "lead_days": 0,
          "precip_amount": 0.0},
    ]
    actuals = {"2026-11-01": 0.12, "2026-11-02": 0.05}
    rows, _ = _build_pop(forecasts, actuals, ("bam", "hrrr"), (0,))
    assert len(rows) == 1
    assert rows[0]["target_date"] == "2026-11-01"
    assert rows[0]["bam"] == 0.1
    assert rows[0]["hrrr"] == 0.15
    assert rows[0]["observed_in"] == 0.12


def test_build_pop_skips_none_amount():
    """A None precip_amount (like NWS) must be excluded from intersection."""
    forecasts = [
        {"source": "bam", "logged_date": "2026-11-01", "lead_days": 0,
          "precip_amount": 0.1},
        {"source": "nws", "logged_date": "2026-11-01", "lead_days": 0,
          "precip_amount": None},
    ]
    actuals = {"2026-11-01": 0.12}
    rows, _ = _build_pop(forecasts, actuals, ("bam", "nws"), (0,))
    assert len(rows) == 0


def test_mae_and_bias():
    rows = [
        {"bam": 0.3, "observed_in": 0.5},
        {"bam": 0.1, "observed_in": 0.0},
    ]
    assert abs(_mae(rows, "bam") - 0.15) < 1e-9
    assert abs(_bias(rows, "bam") - (-0.05)) < 1e-9


def test_subset_by_intensity_excludes_boundaries():
    """lo <= observed < hi."""
    rows = [{"observed_in": 0.05}, {"observed_in": 0.10},
             {"observed_in": 0.20}, {"observed_in": 0.25}]
    subset = _subset_by_intensity(rows, 0.10, 0.25)
    assert len(subset) == 2  # 0.10 and 0.20


def test_bootstrap_paired_mae_ci_accumulates():
    """Smoke test that CI comes back with keys."""
    rows = [
        {"target_date": f"2026-11-{i:02d}", "a": 0.1 + 0.01 * i,
          "b": 0.1, "observed_in": 0.12}
        for i in range(1, 15)
    ]
    r = _bootstrap_paired_mae_ci(rows, "a", "b", n_boot=200)
    assert "point_diff" in r
    assert "ci_lo" in r
    assert "ci_hi" in r


def test_source_tiers_bam_never_dropped():
    """BAM should appear in every amount-based tier (it's the point of this)."""
    for tier_name, spec in SOURCE_TIERS.items():
        if "amount" in tier_name:
            assert "bam" in spec["sources"], f"BAM missing from {tier_name}"


def test_intensity_bins_cover_dry_to_very_heavy():
    names = [b[0] for b in INTENSITY_BINS]
    for n in ("dry", "light", "heavy", "very_heavy"):
        assert n in names
    # Bins must be contiguous and cover the range
    for i in range(len(INTENSITY_BINS) - 1):
        assert INTENSITY_BINS[i][2] == INTENSITY_BINS[i + 1][1]


def test_wet_threshold_matches_scorecard():
    """Keep in sync with prospective_scorecard.WET_EVENT_THRESHOLD_IN."""
    import prospective_scorecard as ps
    assert WET_EVENT_THRESHOLD_IN == ps.WET_EVENT_THRESHOLD_IN

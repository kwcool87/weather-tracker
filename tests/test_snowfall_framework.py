"""Regression tests for backtest/snowfall_framework.py."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from backtest.snowfall_framework import (
    _mae_of, _csi_at, _count_events, _neg,
    EVENT_THRESHOLD_IN, MIN_EVENTS_FOR_CSI_BOOT, STATIONS,
)
from backtest.scientific_verification import MatchedSample


def _make_sample(station: str, target_date: str,
                   v1: float, v2: float, observed: float) -> MatchedSample:
    iu = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return MatchedSample(
        issuance_utc=iu,
        station=station,
        target_date=target_date,
        valid_start_utc=iu,
        valid_end_utc=iu + timedelta(hours=24),
        forecast_lead_h=24.0,
        source_inits={"hrrr": iu - timedelta(hours=1)},
        predictions={
            "v1_drybulb_in": v1,
            "v2_wetbulb_in": v2,
            "climatology_zero": 0.0,
        },
        observed=observed,
        partition="TRAIN",
        hourly_complete=True,
        meta={},
    )


def test_mae_of_variant():
    s = [_make_sample("CMH", "2026-01-01", 0.2, 0.3, 0.1),
          _make_sample("CMH", "2026-01-02", 0.0, 0.0, 0.0)]
    # v1 errors: |0.2-0.1|=0.1, |0.0-0.0|=0.0 → mean 0.05
    assert abs(_mae_of("v1_drybulb_in")(s) - 0.05) < 1e-9


def test_csi_at_perfect_detection():
    s = [_make_sample("CMH", "2026-01-01", 0.5, 0.5, 0.5),  # TP
          _make_sample("CMH", "2026-01-02", 0.0, 0.0, 0.0)]  # TN
    assert _csi_at("v1_drybulb_in", 0.1)(s) == 1.0


def test_csi_at_all_false_alarms():
    s = [_make_sample("CMH", "2026-01-01", 0.5, 0.5, 0.0),  # FP
          _make_sample("CMH", "2026-01-02", 0.0, 0.0, 0.5)]  # FN
    # tp=0, fp=1, fn=1 → csi = 0 / 2 = 0
    assert _csi_at("v1_drybulb_in", 0.1)(s) == 0.0


def test_csi_at_zero_events_returns_zero():
    """All obs below threshold and forecasts below threshold → csi=0 (sentinel)."""
    s = [_make_sample("CMH", "2026-01-01", 0.0, 0.0, 0.0)]
    assert _csi_at("v1_drybulb_in", 0.1)(s) == 0.0


def test_count_events_returns_correct_count():
    s = [_make_sample("CMH", "2026-01-01", 0.0, 0.0, 0.5),
          _make_sample("CMH", "2026-01-02", 0.0, 0.0, 0.05),
          _make_sample("CMH", "2026-01-03", 0.0, 0.0, 0.0)]
    assert _count_events(s, 0.1) == 1  # only 0.5 >= 0.1
    assert _count_events(s, 0.0) == 3  # all >= 0


def test_neg_flips_metric():
    def f(xs): return 0.3
    assert _neg(f)(None) == -0.3


def test_event_threshold_matches_directive():
    """Directive-mandated event threshold is 0.1 in."""
    assert EVENT_THRESHOLD_IN == 0.1


def test_min_events_for_boot_is_at_least_5():
    """Below 5 events we skip CSI bootstrap (noisy)."""
    assert MIN_EVENTS_FOR_CSI_BOOT >= 5


def test_stations_covers_tracker_set():
    for s in ("CMH", "DAY", "IND", "SPI", "FTCY"):
        assert s in STATIONS

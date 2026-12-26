"""Tests for engine.nowcast_verification — precipitation event scoring.

These encode the per-event-class contracts so the operational scorer
can't silently regress. The directive from the user: 'measure arrival,
ending, accumulation, missed precipitation and false dry assurances.
Use the December 23 failure as a permanent regression case.'
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from engine.nowcast_verification import score_issuance, summarize

UTC = timezone.utc
T0 = datetime(2026, 12, 23, 13, 0, tzinfo=UTC)   # the Dec 23 failure anchor


def _nowcast(arrival_min=None, ending_min=None,
             forecast_dbz_at_ftcy=None, accumulation_1h=None):
    """Minimal nowcast payload builder."""
    forecast_dbz_at_ftcy = forecast_dbz_at_ftcy or [-30] * 18
    frames = [
        {"lead_min": 10 * (k + 1),
         "valid_utc": (T0 + timedelta(minutes=10 * (k + 1))).isoformat(),
         "dbz_at_ftcy": forecast_dbz_at_ftcy[k],
         "rainrate_mmhr_at_ftcy": 0.0}
        for k in range(len(forecast_dbz_at_ftcy))
    ]
    return {
        "issuance_utc": T0.isoformat(),
        "status": "ok",
        "arrival_estimate_min": arrival_min,
        "ending_estimate_min": ending_min,
        "accumulation_in_by_hour": {"1": accumulation_1h} if accumulation_1h is not None else {},
        "forecast_frames": frames,
    }


def _obs(dbz_series, start_min=10, cadence_min=10, precip_last_hour=None):
    """Observed series as the FTCY obs would report."""
    out = []
    for k, d in enumerate(dbz_series):
        out.append({
            "valid_utc": (T0 + timedelta(minutes=start_min + k * cadence_min)).isoformat(),
            "dbz_at_ftcy": d,
            "precip_last_hour_in": precip_last_hour,
        })
    return out


# ─────────────────────────────────────────────────────────────────────
# Dec 23 regression — dry prediction while it's actually raining
# ─────────────────────────────────────────────────────────────────────

def test_dec_23_false_dry_assurance_is_classified_false_negative():
    """On 2026-12-23 the engine said 97% dry while rain was observed.
    If the nowcast also missed (predicted all-dry), that is a
    false_negative and MUST be counted in false_dry_assurances."""
    nc = _nowcast(forecast_dbz_at_ftcy=[-30] * 18)
    observed = _obs([30, 35, 32, 28, 25, 20, 15, 10, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    r = score_issuance(nc, observed)
    assert r["event_class"] == "false_negative"
    assert r["actual_event"] is True
    assert r["predicted_event"] is False


def test_false_dry_assurance_counted_in_summary():
    nc = _nowcast(forecast_dbz_at_ftcy=[-30] * 18)
    observed = _obs([30] * 18)
    r = score_issuance(nc, observed)
    s = summarize([r])
    assert s["false_dry_assurances"] == 1
    assert s["contingency_table"]["fn"] == 1
    assert s["detection_rate_POD"] == 0.0


# ─────────────────────────────────────────────────────────────────────
# Four event classes
# ─────────────────────────────────────────────────────────────────────

def test_true_positive_when_both_predict_and_observe_precip():
    nc = _nowcast(arrival_min=30, forecast_dbz_at_ftcy=[-30, -30, 25, 30, 30, 20] + [-30] * 12)
    observed = _obs([-30, -30, 20, 28, 30, 20, 10, 5] + [0] * 10)
    r = score_issuance(nc, observed)
    assert r["event_class"] == "true_positive"
    assert r["arrival_pred_min"] == 30
    # observed arrival: first frame > 20 dBZ in observed — frame 3 (minute 40) has 28
    # but earlier frame 2 at minute 30 has 20 which is NOT > 20. So frame 3 at 40.
    assert r["arrival_obs_min"] == 40
    assert r["arrival_error_min"] == -10


def test_true_negative_when_dry_and_dry():
    nc = _nowcast(forecast_dbz_at_ftcy=[-30] * 18)
    observed = _obs([-30] * 18)
    r = score_issuance(nc, observed)
    assert r["event_class"] == "true_negative"
    assert r["actual_event"] is False
    assert r["predicted_event"] is False


def test_false_positive_when_wet_predicted_dry_observed():
    nc = _nowcast(arrival_min=20, forecast_dbz_at_ftcy=[25, 30, 25, 20] + [-30] * 14)
    observed = _obs([-30] * 18)
    r = score_issuance(nc, observed)
    assert r["event_class"] == "false_positive"
    assert r["actual_event"] is False
    assert r["predicted_event"] is True


# ─────────────────────────────────────────────────────────────────────
# Timing errors
# ─────────────────────────────────────────────────────────────────────

def test_arrival_error_signed():
    """Predicted arrival 30 min, observed 40 min → error = -10 (predicted too early)."""
    nc = _nowcast(arrival_min=30, forecast_dbz_at_ftcy=[25] * 18)
    observed = _obs([-30, -30, -30, 25, 30] + [20] * 13)
    r = score_issuance(nc, observed)
    assert r["arrival_obs_min"] == 40
    assert r["arrival_error_min"] == -10


def test_ending_error_signed():
    """Precip ends: predicted 60 min, observed 80 min."""
    nc = _nowcast(arrival_min=10, ending_min=60, forecast_dbz_at_ftcy=[25, 25, 25, 25, 25, 25, 5, 5, 5, 5] + [-30] * 8)
    observed = _obs([25, 25, 25, 25, 25, 25, 25, 25, 5, 5] + [0] * 8)
    r = score_issuance(nc, observed)
    assert r["arrival_obs_min"] == 10
    assert r["ending_obs_min"] == 90   # frame index 8 → minute 10+8*10 = 90
    assert r["ending_pred_min"] == 60
    assert r["ending_error_min"] == -30


def test_arrival_error_is_none_when_no_event():
    nc = _nowcast(forecast_dbz_at_ftcy=[-30] * 18)
    observed = _obs([-30] * 18)
    r = score_issuance(nc, observed)
    assert r["arrival_error_min"] is None
    assert r["ending_error_min"] is None


# ─────────────────────────────────────────────────────────────────────
# Accumulation MAE
# ─────────────────────────────────────────────────────────────────────

def test_accumulation_mae_1h():
    nc = _nowcast(forecast_dbz_at_ftcy=[30] * 18, accumulation_1h=0.25)
    # Observed: latest frame in the 1-hour window reports 0.10" last hour
    observed = _obs([30] * 18, precip_last_hour=0.10)
    r = score_issuance(nc, observed)
    # Within first hour (window end at T0+60min), frame index 5 (minute 60) has precip=0.10
    assert r["accumulation_mae_in_by_hour"]["1"] == pytest.approx(0.15, abs=0.001)


# ─────────────────────────────────────────────────────────────────────
# Summary aggregation
# ─────────────────────────────────────────────────────────────────────

def test_summary_computes_pod_far_csi():
    records = [
        {"event_class": "true_positive"},
        {"event_class": "true_positive"},
        {"event_class": "false_negative"},   # missed event (dec 23 type)
        {"event_class": "false_positive"},   # false alarm
        {"event_class": "true_negative"},
    ]
    s = summarize(records)
    # tp=2, fn=1, fp=1 → POD = 2/(2+1) = 0.667; FAR = 1/(2+1) = 0.333; CSI = 2/(2+1+1) = 0.5
    assert s["detection_rate_POD"] == pytest.approx(0.667, abs=0.001)
    assert s["false_alarm_rate_FAR"] == pytest.approx(0.333, abs=0.001)
    assert s["critical_success_index_CSI"] == pytest.approx(0.5, abs=0.001)
    assert s["false_dry_assurances"] == 1
    assert s["missed_operating_opportunities"] == 1


def test_summary_empty_records_handled():
    assert summarize([])["n_records"] == 0

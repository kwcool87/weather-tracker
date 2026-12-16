"""Tests for the NEXRAD evaluator — pure-Python helpers, no network."""

from datetime import datetime, timedelta, timezone

from backtest.nexrad_evaluator import (
    _event_scores, _summarise, _gauge_accum_in_window,
    EVENT_THRESHOLD_IN, HORIZON_MINUTES,
)


def test_event_threshold_is_measurable():
    """Any detectable rain counts as an event."""
    assert EVENT_THRESHOLD_IN == 0.01


def test_horizon_minutes_mandated():
    assert set(HORIZON_MINUTES) == {30, 60, 120, 180}


def test_event_scores_perfect():
    r = _event_scores([(0.5, 0.5), (0.0, 0.0), (0.2, 0.3)], 0.01)
    assert r["csi"] == 1.0
    assert r["pod"] == 1.0
    assert r["far"] == 0.0


def test_event_scores_half_detection():
    r = _event_scores([(0.5, 0.5), (0.0, 0.3)], 0.01)
    assert r["pod"] == 0.5


def test_summarise_empty():
    assert _summarise([], []) == {"n": 0}


def test_summarise_nowcast_beats_persistence():
    nowcast = [(0.1, 0.1), (0.2, 0.2), (0.0, 0.0)]      # MAE = 0
    persist = [(0.3, 0.1), (0.5, 0.2), (0.1, 0.0)]      # MAE = 0.2
    s = _summarise(nowcast, persist)
    assert s["mae_nowcast_in"] == 0.0
    assert s["mae_persistence_in"] == 0.2
    assert s["nowcast_beats_persist"] is True
    assert s["mae_delta_in"] == -0.2


def test_summarise_persistence_wins():
    nowcast = [(0.6, 0.1), (0.8, 0.2)]       # MAE = 0.55
    persist = [(0.2, 0.1), (0.3, 0.2)]       # MAE = 0.10
    s = _summarise(nowcast, persist)
    assert s["nowcast_beats_persist"] is False


def test_gauge_accum_sums_hour_windows():
    base = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
    obs = {
        base:                   0.1,
        base + timedelta(hours=1): 0.2,
        base + timedelta(hours=2): 0.3,
        base + timedelta(hours=3): 0.4,
    }
    # Window (base - 1h, base + 2h] should include hours ending at
    # base, base+1h, base+2h
    total = _gauge_accum_in_window(
        obs,
        base - timedelta(hours=1),
        base + timedelta(hours=2),
    )
    assert abs(total - 0.6) < 1e-9


def test_gauge_accum_returns_none_when_hour_missing():
    base = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
    obs = {base: 0.1}   # hour at base+1h missing
    total = _gauge_accum_in_window(
        obs, base - timedelta(hours=1), base + timedelta(hours=1),
    )
    assert total is None


def test_gauge_accum_single_hour():
    base = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
    obs = {base + timedelta(hours=1): 0.5}
    total = _gauge_accum_in_window(obs, base, base + timedelta(hours=1))
    assert abs(total - 0.5) < 1e-9


# --- PR #108 correctness: pre-PR rows excluded by default ---


def test_algorithm_current_is_v4_obs_lag():
    """After the obs-lag correction, the accepted algorithm name
    is v4 obs_lag (supersedes v3 completeness and earlier v2)."""
    from backtest.nexrad_evaluator import ALGORITHM_CURRENT
    assert ALGORITHM_CURRENT == "integrated_v4_obs_lag"


def test_algorithm_filter_excludes_old_rows(tmp_path, monkeypatch):
    """Rows without the current pilot_algorithm must be filtered out
    (pre-PR #108 used final-frame-rate × duration; v2 had no
    completeness check)."""
    import backtest.nexrad_evaluator as E
    import json as _json
    p = tmp_path / "results.jsonl"
    p.write_text(
        # Pre-PR #108 row — no pilot_algorithm field, must be filtered
        _json.dumps({
            "issuance_utc": "2026-08-11T18:00:00+00:00",
            "station_id": "DAY", "horizon_min": 120,
            "nowcast_accum_in": 5.0, "persist_accum_in": 2.0,
        }) + "\n" +
        # v2 row — correctness-superseded, must be filtered too
        _json.dumps({
            "issuance_utc": "2026-08-11T18:00:00+00:00",
            "station_id": "DAY", "horizon_min": 120,
            "nowcast_accum_in": 1.0, "persist_accum_in": 0.5,
            "pilot_algorithm": "integrated_v2_cap53dBZ",
            "forecast_complete": True,
        }) + "\n" +
        # New v3 row — must pass through
        _json.dumps({
            "issuance_utc": "2026-11-01T12:00:00+00:00",
            "station_id": "DAY", "horizon_min": 120,
            "nowcast_accum_in": 0.1, "persist_accum_in": 0.2,
            "pilot_algorithm": E.ALGORITHM_CURRENT,
            "forecast_complete": True,
        }) + "\n"
    )
    monkeypatch.setattr(E, "RESULTS_LOG", p)
    rows = E._load_pilot_results(algorithm=E.ALGORITHM_CURRENT)
    assert len(rows) == 1
    assert rows[0]["station_id"] == "DAY"
    assert rows[0]["pilot_algorithm"] == E.ALGORITHM_CURRENT


def test_algorithm_none_loads_everything(tmp_path, monkeypatch):
    """Passing algorithm=None loads old + new; used for audit, not
    scoring."""
    import backtest.nexrad_evaluator as E
    import json as _json
    p = tmp_path / "results.jsonl"
    p.write_text(
        _json.dumps({"issuance_utc": "x", "station_id": "a",
                      "horizon_min": 60, "nowcast_accum_in": 0,
                      "persist_accum_in": 0}) + "\n" +
        _json.dumps({"issuance_utc": "y", "station_id": "b",
                      "horizon_min": 60, "nowcast_accum_in": 0,
                      "persist_accum_in": 0,
                      "forecast_complete": True,
                      "pilot_algorithm": E.ALGORITHM_CURRENT}) + "\n"
    )
    monkeypatch.setattr(E, "RESULTS_LOG", p)
    assert len(E._load_pilot_results(algorithm=None,
                                       require_complete_forecast=False)) == 2


def test_incomplete_forecast_rows_excluded_by_default(tmp_path, monkeypatch):
    """Directive #3: rows with forecast_complete=False must be
    filtered from scoring (compared against complete gauge data would
    be apples-to-oranges)."""
    import backtest.nexrad_evaluator as E
    import json as _json
    p = tmp_path / "results.jsonl"
    p.write_text(
        _json.dumps({"issuance_utc": "x", "station_id": "a",
                      "horizon_min": 60, "nowcast_accum_in": 0.1,
                      "persist_accum_in": 0.2,
                      "forecast_complete": False,   # incomplete
                      "pilot_algorithm": E.ALGORITHM_CURRENT}) + "\n" +
        _json.dumps({"issuance_utc": "y", "station_id": "b",
                      "horizon_min": 60, "nowcast_accum_in": 0.1,
                      "persist_accum_in": 0.2,
                      "forecast_complete": True,    # complete
                      "pilot_algorithm": E.ALGORITHM_CURRENT}) + "\n"
    )
    monkeypatch.setattr(E, "RESULTS_LOG", p)
    rows = E._load_pilot_results()
    assert len(rows) == 1
    assert rows[0]["station_id"] == "b"


def test_require_complete_false_lets_incomplete_through(tmp_path, monkeypatch):
    """Audit mode: can inspect incomplete rows if explicitly requested."""
    import backtest.nexrad_evaluator as E
    import json as _json
    p = tmp_path / "results.jsonl"
    p.write_text(_json.dumps({
        "issuance_utc": "x", "station_id": "a",
        "horizon_min": 60, "nowcast_accum_in": 0.1,
        "persist_accum_in": 0.2,
        "forecast_complete": False,
        "pilot_algorithm": E.ALGORITHM_CURRENT,
    }) + "\n")
    monkeypatch.setattr(E, "RESULTS_LOG", p)
    assert len(E._load_pilot_results(require_complete_forecast=False)) == 1


def test_hrrr_only_summary_empty():
    from backtest.nexrad_evaluator import _hrrr_only_summary
    assert _hrrr_only_summary([]) == {"n": 0}


def test_hrrr_only_summary_computes_mae_bias():
    from backtest.nexrad_evaluator import _hrrr_only_summary
    r = _hrrr_only_summary([(0.3, 0.1), (0.5, 0.2)])
    assert r["n"] == 2
    # MAE: (0.2 + 0.3) / 2 = 0.25
    assert abs(r["mae_in"] - 0.25) < 1e-6
    # bias: (0.2 + 0.3) / 2 = 0.25
    assert abs(r["bias_in"] - 0.25) < 1e-6


# --- onset-scoring (directive #4 timing) ---


def test_onset_bucket_detects_60min():
    """Accum crosses threshold within first 60 min → bucket '0-60'."""
    from backtest.nexrad_evaluator import _onset_bucket
    assert _onset_bucket({60: 0.05, 120: 0.1, 180: 0.1}, threshold_in=0.01) == "0-60"


def test_onset_bucket_detects_60_to_120():
    from backtest.nexrad_evaluator import _onset_bucket
    assert _onset_bucket({60: 0.0, 120: 0.05, 180: 0.1}, threshold_in=0.01) == "60-120"


def test_onset_bucket_no_onset():
    """Never crosses threshold."""
    from backtest.nexrad_evaluator import _onset_bucket
    assert _onset_bucket({60: 0.0, 120: 0.0, 180: 0.001},
                           threshold_in=0.01) == "no_onset"


def test_onset_bucket_empty_input():
    from backtest.nexrad_evaluator import _onset_bucket
    assert _onset_bucket({}) is None


def test_observed_onset_bucket_detects_first_wet_hour():
    from backtest.nexrad_evaluator import _observed_onset_bucket
    base = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    obs = {
        base + timedelta(hours=1): 0.0,
        base + timedelta(hours=2): 0.05,
        base + timedelta(hours=3): 0.0,
    }
    # Crosses 0.01 at +2h → bucket "60-120"
    assert _observed_onset_bucket(obs, base) == "60-120"


def test_observed_onset_returns_none_when_hour_missing():
    from backtest.nexrad_evaluator import _observed_onset_bucket
    base = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    obs = {base + timedelta(hours=1): 0.0}   # +2h, +3h missing
    assert _observed_onset_bucket(obs, base) is None

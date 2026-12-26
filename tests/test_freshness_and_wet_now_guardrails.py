"""Regression tests for the 2026-12-23 operational failure.

On 2026-12-23 at 08:18 ET, the deployed Cool Weather app displayed:

    Next 1 hour: 97% dry
    Next 2 hours: 96% dry

while rain was actively falling at Fountain City, IN. Root causes:

1. The op-window record being served was issued 2026-12-23T03:00Z with
   valid period 2026-12-23T03:00Z -> 2026-12-23T04:00Z, which had
   ENDED 9+ hours before the user looked. The engine blindly served
   it as "Next 1h" because no freshness filter existed.

2. The engine made no attempt to incorporate the fact that the
   nearest ASOS station was actively reporting precipitation.

These tests encode both failure modes as permanent regressions.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from engine import live_engine

UTC = timezone.utc
NOW = datetime(2026, 12, 23, 13, 18, tzinfo=UTC)   # the exact user-report moment


def _opwin_record(horizon_name, p_dry, valid_start, valid_end, issuance):
    return {
        "variant_id": "op_window_hrrr_cal",
        "station_id": "FTCY",
        "horizon_name": horizon_name,
        "probability_dry": p_dry,
        "probability_wet": 1 - p_dry,
        "valid_start_utc": valid_start.isoformat(),
        "valid_end_utc":   valid_end.isoformat(),
        "valid_period_hours": (valid_end - valid_start).total_seconds() / 3600,
        "issuance_utc": issuance.isoformat(),
        "algorithm_version": "op_win_hrrr_cal_v1",
    }


# ─────────────────────────────────────────────────────────────────────────────
# 1. Freshness filter — stale records must not be published
# ─────────────────────────────────────────────────────────────────────────────

def test_stale_opwindow_record_is_dropped():
    """The exact 2026-12-23 failing record: issued 03:00Z, valid 03-04Z,
    user asked at 13:18Z. Must NOT appear in output."""
    issuance    = datetime(2026, 12, 23,  3,  0, tzinfo=UTC)
    valid_start = datetime(2026, 12, 23,  3,  0, tzinfo=UTC)
    valid_end   = datetime(2026, 12, 23,  4,  0, tzinfo=UTC)
    stale = _opwin_record("op_window_1h", 0.9680, valid_start, valid_end, issuance)
    out = live_engine.operating_windows_from_records([stale], now_utc=NOW)
    assert out == [], (
        f"REGRESSION: stale op-window record was republished. "
        f"Record ended at {valid_end}, user looked at {NOW} "
        f"({(NOW - valid_end).total_seconds()/3600:.1f} h after window ended). "
        f"Got {out!r}"
    )


def test_fresh_opwindow_record_is_kept():
    """Freshly-issued record whose valid period starts now and ends in 1h
    MUST be kept."""
    valid_start = NOW
    valid_end   = NOW + timedelta(hours=1)
    fresh = _opwin_record("op_window_1h", 0.72, valid_start, valid_end, NOW)
    out = live_engine.operating_windows_from_records([fresh], now_utc=NOW)
    assert len(out) == 1
    assert out[0]["probability_dry"] == 0.72
    assert out[0]["horizon"] == "op_window_1h"


def test_record_ending_within_30min_is_dropped():
    """Records whose valid window ends in under 30 minutes have no
    useful future coverage — drop them."""
    valid_start = NOW - timedelta(minutes=50)
    valid_end   = NOW + timedelta(minutes=10)
    nearly_elapsed = _opwin_record("op_window_1h", 0.9, valid_start, valid_end, NOW - timedelta(minutes=50))
    out = live_engine.operating_windows_from_records([nearly_elapsed], now_utc=NOW)
    assert out == []


def test_dec_23_full_reconstruction_drops_all_stale():
    """Full reconstruction of the Dec 23 failure: all 6 stale records
    from the 03:00Z issuance must be dropped at user-view time 13:18Z."""
    issuance_03z = datetime(2026, 12, 23, 3, 0, tzinfo=UTC)
    stale_records = [
        _opwin_record("op_window_1h",  0.9680, issuance_03z, issuance_03z + timedelta(hours=1),  issuance_03z),
        _opwin_record("op_window_2h",  0.9552, issuance_03z, issuance_03z + timedelta(hours=2),  issuance_03z),
        _opwin_record("op_window_4h",  0.9516, issuance_03z, issuance_03z + timedelta(hours=4),  issuance_03z),
        _opwin_record("op_window_6h",  0.9309, issuance_03z, issuance_03z + timedelta(hours=6),  issuance_03z),
        _opwin_record("op_window_8h",  0.8879, issuance_03z, issuance_03z + timedelta(hours=8),  issuance_03z),
        _opwin_record("op_window_12h", 0.3049, issuance_03z, issuance_03z + timedelta(hours=12), issuance_03z),
    ]
    out = live_engine.operating_windows_from_records(stale_records, now_utc=NOW)
    assert out == [], (
        f"REGRESSION: 2026-12-23 failure not caught. "
        f"User saw 'Next 1h: 97% dry' while raining; freshness filter "
        f"should have dropped all 6 records. Got {len(out)} records."
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Wet-now guardrail — p_dry capped during active rain
# ─────────────────────────────────────────────────────────────────────────────

def test_wet_now_caps_short_range_dry_probability():
    fresh = _opwin_record("op_window_1h", 0.95, NOW, NOW + timedelta(hours=1), NOW)
    out = live_engine.operating_windows_from_records(
        [fresh], now_utc=NOW, is_currently_wet=True,
    )
    assert len(out) == 1
    assert out[0]["probability_dry"] == 0.20
    assert out[0]["probability_dry_raw"] == 0.95
    assert out[0]["guardrail"] == "wet_now_cap_0.20"


def test_wet_now_leaves_already_low_dry_prob_alone():
    """If the engine already said 'only 30% chance dry', don't inflate it to 20%."""
    fresh = _opwin_record("op_window_1h", 0.15, NOW, NOW + timedelta(hours=1), NOW)
    out = live_engine.operating_windows_from_records(
        [fresh], now_utc=NOW, is_currently_wet=True,
    )
    assert len(out) == 1
    assert out[0]["probability_dry"] == 0.15
    assert out[0]["guardrail"] is None


def test_dry_now_does_not_cap():
    fresh = _opwin_record("op_window_1h", 0.95, NOW, NOW + timedelta(hours=1), NOW)
    out = live_engine.operating_windows_from_records(
        [fresh], now_utc=NOW, is_currently_wet=False,
    )
    assert len(out) == 1
    assert out[0]["probability_dry"] == 0.95
    assert out[0]["guardrail"] is None


# ─────────────────────────────────────────────────────────────────────────────
# 3. Same freshness policy for exceedance_24h
# ─────────────────────────────────────────────────────────────────────────────

def test_stale_exceedance_record_is_rejected():
    stale = {
        "variant_id": "integrated_engine_v1_full",
        "issuance_utc": (NOW - timedelta(hours=30)).isoformat(),
        "valid_start_utc": (NOW - timedelta(hours=30)).isoformat(),
        "valid_end_utc":   (NOW - timedelta(hours=6)).isoformat(),
        "prob_ge_0.10in": 0.8,
    }
    assert live_engine.exceedance_24h_from_records([stale], now_utc=NOW) is None


def test_fresh_exceedance_record_is_returned():
    fresh = {
        "variant_id": "integrated_engine_v1_full",
        "issuance_utc": NOW.isoformat(),
        "valid_start_utc": NOW.isoformat(),
        "valid_end_utc":   (NOW + timedelta(hours=24)).isoformat(),
        "prob_ge_0.10in": 0.5,
    }
    out = live_engine.exceedance_24h_from_records([fresh], now_utc=NOW)
    assert out is not None
    assert out["probabilities"][0.10] == 0.5


# ─────────────────────────────────────────────────────────────────────────────
# 4. Frontend regression: index.html must enforce defense-in-depth
# ─────────────────────────────────────────────────────────────────────────────

def test_index_html_enforces_opwindow_freshness_client_side():
    """The frontend must independently reject stale op-window records
    even if the backend fails to filter them. This is defense in depth."""
    src = (Path(__file__).resolve().parent.parent / "index.html").read_text()
    # Look for the client-side freshness check
    assert "valid_end_utc" in src and "freshnessFloor" in src, (
        "index.html does not independently enforce op-window freshness. "
        "renderOpWindows must filter records whose valid_end_utc has passed, "
        "as defense in depth against a backend that leaks stale records."
    )


def test_index_html_has_wet_now_banner():
    """The 'currently raining' banner must be present so an active rain
    observation is impossible to miss."""
    src = (Path(__file__).resolve().parent.parent / "index.html").read_text()
    assert "is_wet_now" in src, (
        "index.html does not surface is_wet_now — users must see active "
        "precipitation observations prominently."
    )


def test_index_html_has_stale_engine_banner():
    src = (Path(__file__).resolve().parent.parent / "index.html").read_text()
    assert "Engine is" in src and "stale" in src.lower(), (
        "index.html does not warn when the engine's last issuance is stale."
    )


def test_fetch_observed_current_resolves_under_isolated_mode():
    """The workflow runs `python -I engine/live_engine.py`. -I strips
    the script dir from sys.path, which previously broke the
    `from engine.current_obs import ...` deferred import inside
    fetch_observed_current(). The engine must self-root sys.path so
    its own submodule imports work in isolated mode too.

    We test the EXACT command the workflow uses, but only exercise the
    deferred import — we don't want to hit the live network from CI."""
    import subprocess
    import sys as _sys
    root = Path(__file__).resolve().parent.parent
    # Equivalent to `python -I` + import the engine module + call the
    # function that in turn triggers the deferred `from engine.current_obs`
    # import. urlopen is monkey-patched so no network is hit.
    script = (
        "import sys, urllib.request, json;\n"
        "urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('mocked'));\n"
        "sys.argv = ['engine/live_engine.py'];\n"
        "import runpy;\n"
        "try: runpy.run_path('engine/live_engine.py', run_name='__noop__')\n"
        "except Exception: pass\n"
        "from engine import live_engine as le;\n"
        "obs = le.fetch_observed_current()  # must not raise ImportError\n"
        "print('OK')\n"
    )
    result = subprocess.run(
        [_sys.executable, "-I", "-c", script],
        capture_output=True, text=True, timeout=30, cwd=str(root),
    )
    assert "OK" in result.stdout and "ModuleNotFoundError" not in result.stderr, (
        f"REGRESSION: `python -I` can't import engine.current_obs. "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )

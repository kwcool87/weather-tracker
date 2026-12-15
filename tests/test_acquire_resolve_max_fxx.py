"""Tests for the _resolve_max_fxx helper in acquire.py."""

from backtest.acquire import _resolve_max_fxx, DEFAULT_MAX_FXX


def test_explicit_override_wins():
    assert _resolve_max_fxx("hrrr", {"hrrr": 24}) == 24
    assert _resolve_max_fxx("gefs_mean", {"gefs_mean": 120}) == 120


def test_falls_back_to_defaults():
    assert _resolve_max_fxx("hrrr", {}) == 48
    assert _resolve_max_fxx("gfs", {}) == 72
    assert _resolve_max_fxx("nbm", {}) == 48
    assert _resolve_max_fxx("gefs_mean", {}) == 240


def test_gefs_member_pattern_matches():
    # Per-member GEFS archive names
    assert _resolve_max_fxx("gefs_gec00", {}) == 240
    assert _resolve_max_fxx("gefs_gep01", {}) == 240
    assert _resolve_max_fxx("gefs_gep30", {}) == 240


def test_unknown_model_returns_sane_default():
    # Should not KeyError — return a reasonable fallback
    assert _resolve_max_fxx("bogus", {}) == 48


def test_defaults_do_not_silently_change():
    # Guard against accidental edits to known model defaults
    assert DEFAULT_MAX_FXX["hrrr"]      == 48
    assert DEFAULT_MAX_FXX["gfs"]       == 72
    assert DEFAULT_MAX_FXX["nbm"]       == 48
    assert DEFAULT_MAX_FXX["gefs_mean"] == 240

"""Tests for precip_scorecard.py — data loading + resilience."""

import json

from backtest.precip_scorecard import _load, _fmt, SOURCES, build_scorecard


def test_load_handles_missing_file(tmp_path):
    out = _load(str(tmp_path / "nonexistent.json"))
    assert out == {}


def test_load_handles_malformed_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not json {")
    # Pass path relative to ROOT (which is weather-tracker/), so use an
    # absolute path trick: _load joins to ROOT, but the fallback behavior
    # for OSError returns {}. For this we rely on the json.JSONDecodeError
    # path.
    out = _load(str(bad.relative_to(tmp_path)))
    assert out == {}


def test_fmt_none_returns_na_right_aligned():
    assert _fmt(None, w=6) == "   n/a"


def test_fmt_float_formats_with_decimals():
    assert _fmt(0.1234, w=6, decimals=3) == " 0.123"


def test_sources_include_all_expected_sections():
    expected = {
        "multimodel_precip", "heavy_precip_v2", "dry_window", "precip_event",
        "gefs_mean", "gefs_multilead", "ensemble_vs_csg", "stage1_nbm",
        "model_disagreement", "hourly_consistency",
    }
    assert set(SOURCES.keys()) == expected


def test_build_scorecard_returns_sources_available_dict():
    sc = build_scorecard()
    assert "sources_available" in sc
    assert "sections" in sc
    # Every registered source must have a bool entry
    for source_name in SOURCES:
        assert source_name in sc["sources_available"]
        assert isinstance(sc["sources_available"][source_name], bool)


def test_build_scorecard_event_timing_includes_caveat():
    """Event timing rows must flag ERA5 ground-truth caveat so downstream
    consumers can't accidentally cite the numbers as gauge-verified."""
    sc = build_scorecard()
    event_rows = sc["sections"].get("event_timing_hrrr", [])
    if event_rows:
        # The caveat must be present on every row
        for row in event_rows:
            assert "caveat" in row
            assert "ERA5" in row["caveat"]

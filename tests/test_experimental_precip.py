"""Tests for experimental_precip.py — immutability and schema."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from experimental_precip import (
    issue_experimental_forecasts, append_experimental_forecasts,
    ALGORITHM_VERSIONS, INDEPENDENT_SOURCES,
)


def test_algorithm_version_stability():
    """Algorithm version strings are archive-visible contracts;
    any change to them must be deliberate and bump the version
    identifier so historical forecasts stay interpretable."""
    assert ALGORITHM_VERSIONS["independent_equal_blend"] == "equal_mean_HGE_v1"
    assert ALGORITHM_VERSIONS["independent_gefs_mean"]   == "gefs_mean_v1"
    assert ALGORITHM_VERSIONS["independent_ensemble"]    == "three_model_minmax_v1"


def test_independent_sources_excludes_bam():
    """BAM must never contribute to independent forecasts."""
    assert "bam" not in INDEPENDENT_SOURCES


def test_independent_sources_excludes_nws_nbm():
    """NWS and NBM belong to ENHANCED family, not independent."""
    assert "nws" not in INDEPENDENT_SOURCES
    assert "nbm" not in INDEPENDENT_SOURCES


def test_append_is_idempotent(tmp_path):
    """Re-running on the same inputs must not duplicate records."""
    records = [{
        "issuance_utc":   "2026-01-01T00:00:00+00:00",
        "station_id":     "IND",
        "target_date":    "2026-01-01",
        "lead_days":      0,
        "experimental":   True,
        "source_inits":   {"hrrr": "2026-01-01T06:00:00+00:00"},
        "source_values":  {"hrrr": 0.1},
        "family":         "independent",
        "variant_id":     "independent_equal_blend",
        "algorithm_version": "equal_mean_HGE_v1",
        "forecast_in":    0.1,
    }]

    archive = tmp_path / "exp_archive.jsonl"
    with patch("experimental_precip.ARCHIVE_PATH", archive):
        n1 = append_experimental_forecasts(records)
        n2 = append_experimental_forecasts(records)
    assert n1 == 1
    assert n2 == 0
    # File has exactly one record
    lines = [l for l in archive.read_text().splitlines() if l.strip()]
    assert len(lines) == 1


def test_different_source_inits_creates_new_record(tmp_path):
    """A newer init cycle for the same target must append — never overwrite."""
    rec1 = {
        "issuance_utc":   "2026-01-01T00:00:00+00:00",
        "station_id":     "IND",
        "target_date":    "2026-01-01",
        "lead_days":      0,
        "experimental":   True,
        "source_inits":   {"hrrr": "2026-01-01T06:00:00+00:00"},
        "source_values":  {"hrrr": 0.1},
        "family":         "independent",
        "variant_id":     "independent_equal_blend",
        "algorithm_version": "equal_mean_HGE_v1",
        "forecast_in":    0.1,
    }
    rec2 = dict(rec1,
                source_inits={"hrrr": "2026-01-01T12:00:00+00:00"},
                issuance_utc="2026-01-01T13:00:00+00:00",
                forecast_in=0.15)

    archive = tmp_path / "exp_archive.jsonl"
    with patch("experimental_precip.ARCHIVE_PATH", archive):
        append_experimental_forecasts([rec1])
        n = append_experimental_forecasts([rec2])
    assert n == 1
    lines = [l for l in archive.read_text().splitlines() if l.strip()]
    assert len(lines) == 2


def test_each_record_has_required_fields():
    """Every record must carry the immutable provenance the directive specifies."""
    required = {
        "issuance_utc", "station_id", "target_date", "lead_days",
        "experimental", "source_inits", "source_values", "family",
        "variant_id", "algorithm_version", "forecast_in",
    }
    records = issue_experimental_forecasts()
    for r in records:
        missing = required - set(r.keys())
        assert not missing, f"Record missing fields: {missing}"
        assert r["experimental"] is True
        assert r["family"] == "independent"


def test_all_three_variants_produced_per_station():
    """Three variants must be produced per (station, target)."""
    records = issue_experimental_forecasts()
    by_station_date = {}
    for r in records:
        key = (r["station_id"], r["target_date"])
        by_station_date.setdefault(key, []).append(r["variant_id"])
    for key, variants in by_station_date.items():
        assert set(variants) == {
            "independent_equal_blend",
            "independent_gefs_mean",
            "independent_ensemble_range",
        }, f"Station {key} has wrong variants: {variants}"


def test_equal_blend_is_mean_of_three():
    """Verify math — equal blend = mean(HRRR, GFS, GEFS_mean)."""
    records = issue_experimental_forecasts()
    for r in records:
        if r["variant_id"] != "independent_equal_blend":
            continue
        values = [r["source_values"][m] for m in INDEPENDENT_SOURCES]
        expected = round(sum(values) / len(values), 4)
        assert abs(r["forecast_in"] - expected) < 1e-9

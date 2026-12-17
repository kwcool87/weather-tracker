"""Regression tests for backtest/data_coverage.py gap identification."""
from __future__ import annotations

import pytest

from backtest.data_coverage import (
    identify_gaps,
    PRECIP_REQUIRED_VARIABLE,
    PRIMARY_MODELS,
    EXPECTED_STATIONS,
    MIN_IEM_HOURS_PER_MONTH,
)


def test_identify_gaps_apcp_missing_flagged():
    models = {"hrrr": {"2026-01": {"variables": ["TMP_2m"], "stations": list(EXPECTED_STATIONS)}}}
    g = identify_gaps(models, iem_hourly={}, om_hourly={}, mrms_hourly={})
    assert "hrrr" in g["precip_variable_missing_by_month"]
    assert "2026-01" in g["precip_variable_missing_by_month"]["hrrr"]


def test_identify_gaps_apcp_present_not_flagged():
    models = {"hrrr": {"2026-01": {"variables": [PRECIP_REQUIRED_VARIABLE],
                                        "stations": list(EXPECTED_STATIONS)}}}
    g = identify_gaps(models, iem_hourly={}, om_hourly={}, mrms_hourly={})
    assert "hrrr" not in g["precip_variable_missing_by_month"]


def test_identify_gaps_missing_station():
    models = {"hrrr": {"2026-01": {"variables": [PRECIP_REQUIRED_VARIABLE],
                                        "stations": ["CMH", "DAY"]}}}
    g = identify_gaps(models, iem_hourly={}, om_hourly={}, mrms_hourly={})
    gap = g["stations_missing_by_model_month"]["hrrr"]["2026-01"]
    for s in ("FTCY", "IND", "SPI"):
        assert s in gap
    for s in ("CMH", "DAY"):
        assert s not in gap


def test_identify_gaps_iem_sparse_flagged():
    iem = {"CMH": {"2026-12": 300}}
    g = identify_gaps({}, iem_hourly=iem, om_hourly={}, mrms_hourly={})
    assert "CMH" in g["iem_month_sparse"]
    assert g["iem_month_sparse"]["CMH"][0]["month"] == "2026-12"


def test_identify_gaps_iem_full_month_not_flagged():
    iem = {"CMH": {"2026-01": 744}}
    g = identify_gaps({}, iem_hourly=iem, om_hourly={}, mrms_hourly={})
    assert "CMH" not in g["iem_month_sparse"]


def test_identify_gaps_empty_mrms_flagged():
    g = identify_gaps({}, iem_hourly={}, om_hourly={}, mrms_hourly={})
    assert g["mrms_coverage"] == "none"
    assert any("MRMS" in n for n in g["notes"])


def test_identify_gaps_partial_mrms_not_empty_flag():
    mrms = {"CMH": {"2026-10": 100}}
    g = identify_gaps({}, iem_hourly={}, om_hourly={}, mrms_hourly=mrms)
    assert g["mrms_coverage"] == "partial"


def test_identify_gaps_gefs_members_counted():
    models = {
        "gefs_gec00": {"2026-10": {"variables": [PRECIP_REQUIRED_VARIABLE],
                                      "stations": list(EXPECTED_STATIONS)}},
        "gefs_gep01": {"2026-10": {"variables": [PRECIP_REQUIRED_VARIABLE],
                                      "stations": list(EXPECTED_STATIONS)}},
    }
    g = identify_gaps(models, iem_hourly={}, om_hourly={}, mrms_hourly={})
    assert "gefs_gec00" in g["gefs_members_present"]
    assert "gefs_gep01" in g["gefs_members_present"]
    assert any("31-member" in n or "31 members" in n or "(expect 31)" in n
                for n in g["notes"])


def test_primary_models_includes_hrrr_gfs_gefs_mean():
    for m in ("hrrr", "gfs", "gefs_mean"):
        assert m in PRIMARY_MODELS


def test_expected_stations_covers_tracker_set():
    for s in ("CMH", "DAY", "FTCY", "IND", "SPI"):
        assert s in EXPECTED_STATIONS

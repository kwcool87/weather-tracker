"""
Regression tests for the acquisition driver and its support utilities.

Covers:
  - plausibility check accepts/rejects correctly
  - existing_keys() reads the JSONL store round-trip
  - plan skips (model, init, fxx, var) triples whose stations are all
    already present
  - plan still includes triples where ANY station is missing
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import datastore as ds
from backtest import acquire


# ───── datastore helpers ─────────────────────────────────────────────────

def test_plausible_accepts_in_range():
    assert ds.plausible("TMP_2m", 285.0) is True


def test_plausible_rejects_out_of_range():
    assert ds.plausible("TMP_2m", 700.0) is False
    assert ds.plausible("TMP_2m", 50.0) is False


def test_plausible_rejects_unknown_variable():
    assert ds.plausible("NO_SUCH_VAR", 42.0) is False


def test_plausible_rejects_none():
    assert ds.plausible("TMP_2m", None) is False


def test_existing_keys_reads_what_was_written(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA_ROOT", tmp_path)
    ds.write_records([{
        "station_id":     "FTCY", "model": "hrrr",
        "init_datetime":  "2026-12-05T12:00:00+00:00",
        "fxx":            24, "valid_datetime": "2026-12-06T12:00:00+00:00",
        "variable":       "TMP_2m", "value": 285.0, "units": "K",
        "grid_lat": 40.0, "grid_lon": -85.0, "distance_km": 1.0,
        "source_idx": "x", "retrieved_at": "2026-12-14T00:00:00Z",
    }])
    keys = ds.existing_keys("hrrr")
    assert ("FTCY", "hrrr", "2026-12-05T12:00:00+00:00", 24, "TMP_2m") in keys


# ───── planner ──────────────────────────────────────────────────────────

def test_plan_skips_fully_covered_units(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA_ROOT", tmp_path)
    stations = [{"id": "FTCY", "lat": 40.0, "lon": -85.0, "role": "primary"}]
    # Pre-seed every station for one (model, init, fxx, var)
    for v in ["TMP_2m"]:
        ds.write_records([{
            "station_id":     "FTCY", "model": "hrrr",
            "init_datetime":  "2026-12-07T06:00:00+00:00",
            "fxx":            1, "valid_datetime": "2026-12-07T07:00:00+00:00",
            "variable":       v, "value": 280.0, "units": "K",
            "grid_lat": 40.0, "grid_lon": -85.0, "distance_km": 1.0,
            "source_idx": "x", "retrieved_at": "2026-12-14T00:00:00Z",
        }])
    existing = {"hrrr": ds.existing_keys("hrrr")}
    units = acquire._plan(
        start="2026-12-07", end="2026-12-07",
        models=["hrrr"], cycles=[6],
        variables=["TMP_2m"], max_fxx={"hrrr": 1, "gfs": 1, "nbm": 1},
        stations=stations, existing_by_model=existing,
    )
    assert units == [], f"expected no work; got {units}"


def test_plan_includes_missing_station(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA_ROOT", tmp_path)
    stations = [
        {"id": "FTCY", "lat": 40.0, "lon": -85.0, "role": "primary"},
        {"id": "IND",  "lat": 39.7, "lon": -86.3, "role": "replica"},
    ]
    # FTCY present; IND missing → plan must include the triple
    ds.write_records([{
        "station_id":     "FTCY", "model": "hrrr",
        "init_datetime":  "2026-12-07T06:00:00+00:00",
        "fxx":            1, "valid_datetime": "2026-12-07T07:00:00+00:00",
        "variable":       "TMP_2m", "value": 280.0, "units": "K",
        "grid_lat": 40.0, "grid_lon": -85.0, "distance_km": 1.0,
        "source_idx": "x", "retrieved_at": "2026-12-14T00:00:00Z",
    }])
    existing = {"hrrr": ds.existing_keys("hrrr")}
    units = acquire._plan(
        start="2026-12-07", end="2026-12-07",
        models=["hrrr"], cycles=[6],
        variables=["TMP_2m"], max_fxx={"hrrr": 1, "gfs": 1, "nbm": 1},
        stations=stations, existing_by_model=existing,
    )
    assert units == [("hrrr", "2026-12-07", 6, 1, "TMP_2m")], (
        f"missing-station triple should still be planned; got {units}"
    )

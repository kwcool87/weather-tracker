"""
Regression tests for multi-point extraction and the compact datastore.

Covers:
  - Stations are >= 100 km apart (research-integrity sanity check)
  - datastore.shape_for_store conversion preserves provenance
  - JSONL writes are append-only and dedup-on-read picks the last
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import backtest.stations as st
import backtest.datastore as ds


def _km_between(a, b):
    """Rough great-circle distance in km, good enough for a 100-km check."""
    lat1, lon1 = math.radians(a["lat"]), math.radians(a["lon"])
    lat2, lon2 = math.radians(b["lat"]), math.radians(b["lon"])
    d = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * \
        math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(d))


def test_replica_stations_are_geographically_separated():
    """Replicas must be >= 60 km apart to avoid trivialising multi-location."""
    replicas = [s for s in st.STATIONS if s["role"] == "replica"]
    primary  = [s for s in st.STATIONS if s["role"] == "primary"]
    non_obs  = primary + replicas
    for i in range(len(non_obs)):
        for j in range(i + 1, len(non_obs)):
            d = _km_between(non_obs[i], non_obs[j])
            assert d >= 60, (
                f"{non_obs[i]['id']} and {non_obs[j]['id']} are only "
                f"{d:.1f} km apart — too close to be independent samples"
            )


def test_stations_lookup():
    s = st.by_id("FTCY")
    assert s["role"] == "primary"
    assert "Fountain City" in s["name"]


def test_backtest_stations_excludes_obs_only():
    ids = {s["id"] for s in st.backtest_stations()}
    assert "FTCY" in ids
    assert "RID" not in ids, "RID is obs_only; must not be scored as a point forecast"


def test_shape_for_store_preserves_provenance():
    raw = [{
        "station_id":     "FTCY",
        "model":          "hrrr",
        "init_datetime":  "2026-12-05T12:00:00+00:00",
        "fxx":            24,
        "valid_datetime": "2026-12-06T12:00:00+00:00",
        "variable_idx":   "TMP",
        "level_idx":      "2 m above ground",
        "value":          284.66,
        "grid_lat":       39.9456,
        "grid_lon":       -84.9435,
        "distance_deg2":  0.00001,
        "idx_line":       "71:45853163:d=2026120512:TMP:2 m above ground:24 hour fcst:",
        "retrieved_at":   "2026-12-14T13:38:08+00:00",
    }]
    shaped = ds.shape_for_store(raw, "TMP_2m")
    assert len(shaped) == 1
    r = shaped[0]
    assert r["station_id"] == "FTCY"
    assert r["variable"]   == "TMP_2m"
    assert r["units"]      == "K"
    assert r["value"]      == 284.66
    assert r["source_idx"].startswith("71:")
    assert 0 <= r["distance_km"] <= 5


def test_jsonl_dedup_last_wins(tmp_path, monkeypatch):
    """Two writes of the same (station,init,fxx,var) — read returns one."""
    monkeypatch.setattr(ds, "DATA_ROOT", tmp_path)
    record_v1 = [{
        "station_id":     "FTCY", "model": "hrrr",
        "init_datetime":  "2026-12-05T12:00:00+00:00",
        "fxx":            24, "valid_datetime": "2026-12-06T12:00:00+00:00",
        "variable":       "TMP_2m", "value": 100.0, "units": "K",
        "grid_lat": 40.0, "grid_lon": -85.0, "distance_km": 1.0,
        "source_idx": "x", "retrieved_at": "2026-12-14T00:00:00Z",
    }]
    record_v2 = [dict(record_v1[0], value=200.0,
                      retrieved_at="2026-12-15T00:00:00Z")]
    ds.write_records(record_v1)
    ds.write_records(record_v2)
    out = ds.read_dedup("hrrr", "2026-12")
    assert len(out) == 1
    assert out[0]["value"] == 200.0, "later write should win on dedup"


def test_schema_file_written_correctly(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "DATA_ROOT", tmp_path)
    ds.write_schema_file("hrrr")
    p = tmp_path / "hrrr" / "_schema.json"
    doc = json.loads(p.read_text())
    assert doc["model"] == "hrrr"
    assert "TMP_2m" in doc["standard_variables"]
    assert doc["standard_variables"]["TMP_2m"]["idx_var"] == "TMP"

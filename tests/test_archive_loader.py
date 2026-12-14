"""
Regression tests for backtest/archive_loader.py.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import archive_loader as al


def _make_hourly_records(station, init_iso, variable, hour_to_value):
    return [{
        "station_id":   station,
        "model":        "hrrr",
        "init_datetime": init_iso,
        "fxx":          fxx,
        "valid_datetime": "ignored",
        "variable":     variable,
        "value":        v,
        "units":        "K",
        "grid_lat":     40.0, "grid_lon": -85.0,
        "distance_km":  1.0,
        "source_idx":   "x",
        "retrieved_at": "2026-12-14T00:00:00Z",
    } for fxx, v in hour_to_value.items()]


def test_daily_rows_aggregate_min_max_per_local_day():
    # 2026-12-05 06Z run: HRRR fxx 1..24 covers 07Z 2026-12-05 to 06Z
    # 2026-12-06 UTC. In ET (UTC-5 Dec) that's roughly 02:00-01:00 EST
    # the next day.
    records = _make_hourly_records(
        station="FTCY",
        init_iso="2026-12-05T06:00:00+00:00",
        variable="TMP_2m",
        # Make a clear diurnal pattern: cold overnight, warm midday
        hour_to_value={fxx: (280.0 + 5.0 * abs((fxx - 12) / 12))
                       for fxx in range(1, 25)},
    )
    rows = al.daily_rows_from_archive(records)
    # Expect ≥ 1 daily row with sensible min/max separation
    assert rows, "no daily rows emitted"
    for r in rows:
        assert r["high"] >= r["low"]
        assert r["source"] == "hrrr_archive"
        assert r["station_id"] == "FTCY"


def test_daily_rows_skip_sparse_days():
    # Only 3 hourly samples — below the 6-hour minimum
    records = _make_hourly_records(
        station="FTCY",
        init_iso="2026-12-05T06:00:00+00:00",
        variable="TMP_2m",
        hour_to_value={1: 285.0, 2: 286.0, 3: 287.0},
    )
    rows = al.daily_rows_from_archive(records)
    assert rows == [], "sparse-day rows should be dropped, not emitted"


def test_daily_rows_separate_stations():
    """Each station gets its own daily rows, no cross-contamination."""
    records = (
        _make_hourly_records("FTCY", "2026-12-05T06:00:00+00:00", "TMP_2m",
                             {fxx: 280.0 + fxx * 0.5 for fxx in range(1, 25)}) +
        _make_hourly_records("IND",  "2026-12-05T06:00:00+00:00", "TMP_2m",
                             {fxx: 275.0 + fxx * 0.5 for fxx in range(1, 25)})
    )
    rows = al.daily_rows_from_archive(records)
    stations = set(r["station_id"] for r in rows)
    assert stations == {"FTCY", "IND"}
    # IND should be colder than FTCY on any shared day
    ftcy_rows = [r for r in rows if r["station_id"] == "FTCY"]
    ind_rows  = [r for r in rows if r["station_id"] == "IND"]
    for fr in ftcy_rows:
        for ir in ind_rows:
            if fr["target_date"] == ir["target_date"]:
                assert fr["high"] > ir["high"]


def test_load_observations_empty_when_no_files(tmp_path, monkeypatch):
    monkeypatch.setattr(al, "DATA_ROOT", tmp_path)
    assert al.load_observations() == {}


def test_load_observations_reads_station_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(al, "DATA_ROOT", tmp_path)
    obs_dir = tmp_path / "observations"
    obs_dir.mkdir(parents=True)
    (obs_dir / "FTCY.jsonl").write_text(
        json.dumps({"station_id": "FTCY", "date": "2026-12-05",
                    "high": 62, "low": 48}) + "\n"
    )
    out = al.load_observations()
    assert "FTCY" in out
    assert out["FTCY"]["2026-12-05"]["high"] == 62


def test_load_archive_dedup():
    """Later records with same key override earlier ones (loader round-trip)."""
    import tempfile
    from pathlib import Path as _P
    with tempfile.TemporaryDirectory() as tmp:
        root = _P(tmp)
        import backtest.archive_loader as _al
        _al.DATA_ROOT = root
        (root / "hrrr").mkdir(parents=True)
        p = root / "hrrr" / "2026-12.jsonl"
        base = {
            "station_id": "FTCY", "model": "hrrr",
            "init_datetime": "2026-12-05T06:00:00+00:00",
            "fxx": 5, "valid_datetime": "ign",
            "variable": "TMP_2m", "value": 283.0, "units": "K",
            "grid_lat": 40, "grid_lon": -85, "distance_km": 1,
            "source_idx": "x", "retrieved_at": "2026-12-14T00:00:00Z",
        }
        updated = dict(base, value=290.0, retrieved_at="2026-12-15T00:00:00Z")
        with open(p, "w") as fp:
            fp.write(json.dumps(base) + "\n")
            fp.write(json.dumps(updated) + "\n")
        recs = _al.load_archive("hrrr")
        assert len(recs) == 1
        assert recs[0]["value"] == 290.0, "last write should win"

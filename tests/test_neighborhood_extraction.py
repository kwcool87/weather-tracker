"""Tests for the spatial-neighborhood extraction (archive_fetch.py).

Uses a synthetic in-memory GRIB-like dataset via xarray to validate
the great-circle distance filter without downloading GRIB bytes.
"""

from __future__ import annotations

import io
import math

import pytest

numpy = pytest.importorskip("numpy")
xr = pytest.importorskip("xarray")


def _make_synthetic_grib_stub(radius_deg: float = 0.5, grid_n: int = 21):
    """Create a synthetic xarray.Dataset mirroring the shape we expect
    from fetch_message_bytes → extract_*. Grid is a regular lat/lon
    centered at (39.9, -84.9) (near FTCY)."""
    center_lat, center_lon = 39.9, -84.9
    lats = numpy.linspace(center_lat - radius_deg, center_lat + radius_deg, grid_n)
    lons = numpy.linspace(center_lon - radius_deg, center_lon + radius_deg, grid_n)
    # synthetic APCP: a Gaussian bump centred at (center_lat, center_lon)
    lon2, lat2 = numpy.meshgrid(lons, lats)
    vals = 10.0 * numpy.exp(-(((lat2 - center_lat) * 50) ** 2 +
                                ((lon2 - center_lon) * 50) ** 2))
    ds = xr.Dataset(
        {"tp": (["latitude", "longitude"], vals)},
        coords={"latitude": lats, "longitude": lons},
    )
    return ds, center_lat, center_lon


def test_extract_neighborhood_filters_to_radius(monkeypatch, tmp_path):
    """Grid cells within radius_km of center must be returned; cells
    beyond must not."""
    ds, clat, clon = _make_synthetic_grib_stub()
    # Monkeypatch extract_neighborhood's xarray.open_dataset
    from backtest import archive_fetch

    original_open = xr.open_dataset
    def fake_open(path, engine=None, backend_kwargs=None):
        return ds
    monkeypatch.setattr(xr, "open_dataset", fake_open)
    try:
        points, meta = archive_fetch.extract_neighborhood(
            b"dummy-grib", lat=clat, lon=clon, radius_km=30
        )
    finally:
        monkeypatch.setattr(xr, "open_dataset", original_open)
    # All returned points within 30 km
    for p in points:
        assert p["distance_km"] <= 30.0
    # Nearest point is the centre (distance ~0)
    assert points[0]["distance_km"] < 1.0
    # sorted ascending
    assert all(points[i]["distance_km"] <= points[i+1]["distance_km"]
                for i in range(len(points)-1))
    # meta reports correct count
    assert meta["n_points"] == len(points)
    assert meta["radius_km"] == 30
    assert meta["center_lat"] == clat


def test_extract_neighborhood_smaller_radius_fewer_cells(monkeypatch):
    """A tighter radius must return a subset of a wider radius's cells."""
    ds, clat, clon = _make_synthetic_grib_stub()
    from backtest import archive_fetch
    original_open = xr.open_dataset
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: ds)
    try:
        p_wide, _ = archive_fetch.extract_neighborhood(b"x", clat, clon, 50)
        p_tight, _ = archive_fetch.extract_neighborhood(b"x", clat, clon, 10)
    finally:
        monkeypatch.setattr(xr, "open_dataset", original_open)
    assert len(p_tight) < len(p_wide)
    # Every tight point should also appear in wide (by (lat, lon))
    wide_set = {(round(p["grid_lat"], 4), round(p["grid_lon"], 4))
                 for p in p_wide}
    for p in p_tight:
        assert (round(p["grid_lat"], 4), round(p["grid_lon"], 4)) in wide_set


def test_extract_neighborhood_zero_radius_returns_only_nearest(monkeypatch):
    """A tiny radius returns only the single closest grid point."""
    ds, clat, clon = _make_synthetic_grib_stub(grid_n=11)
    from backtest import archive_fetch
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: ds)
    # Grid spacing in the synthetic dataset: 1.0/10 ≈ 0.1° ≈ 11 km
    p, meta = archive_fetch.extract_neighborhood(b"x", clat, clon, 5)
    assert len(p) == 1
    assert p[0]["distance_km"] < 5.0


def test_extract_neighborhood_meta_contains_center_and_radius(monkeypatch):
    ds, clat, clon = _make_synthetic_grib_stub()
    from backtest import archive_fetch
    monkeypatch.setattr(xr, "open_dataset", lambda *a, **k: ds)
    _, meta = archive_fetch.extract_neighborhood(b"x", 39.0, -85.0, 20)
    assert meta["center_lat"] == 39.0
    assert meta["center_lon"] == -85.0
    assert meta["radius_km"] == 20

"""Tests for the radar nowcasting infrastructure (no network calls)."""

from datetime import datetime, timedelta, timezone

from backtest.nexrad_nowcast import (
    dbz_to_rate_mm_h, mrms_reflectivity_key, mrms_reflectivity_prefix,
    parse_mrms_key_timestamp, pick_nearest_key,
    BBOX, STATION_COORDS, REFLECTIVITY_KEY_TEMPLATE,
    REFLECTIVITY_PRODUCT, ZR_A, ZR_B,
)


def test_zr_relationship_parameters():
    assert ZR_A == 200.0
    assert ZR_B == 1.6


def test_dbz_to_rate_zero_at_zero():
    assert dbz_to_rate_mm_h(0.0) == 0.0


def test_dbz_to_rate_zero_at_negative():
    assert dbz_to_rate_mm_h(-10.0) == 0.0


def test_dbz_to_rate_positive_at_20dbz():
    # 20 dBZ: Z=100, R = (100/200)^(1/1.6) = 0.5^0.625
    r = dbz_to_rate_mm_h(20.0)
    assert r > 0
    # 20 dBZ typically corresponds to ~0.6 mm/h light precip
    assert 0.5 < r < 0.8


def test_dbz_to_rate_monotonic():
    """Higher dBZ → higher rate."""
    r1 = dbz_to_rate_mm_h(10.0)
    r2 = dbz_to_rate_mm_h(20.0)
    r3 = dbz_to_rate_mm_h(30.0)
    r4 = dbz_to_rate_mm_h(40.0)
    assert r1 < r2 < r3 < r4


def test_40dbz_heavy_rate():
    # 40 dBZ is a thunderstorm — rate should be > 10 mm/h
    r = dbz_to_rate_mm_h(40.0)
    assert r > 10.0


def test_bbox_covers_all_stations():
    """BBOX must contain all 5 verification stations."""
    for sid, (lat, lon) in STATION_COORDS.items():
        assert BBOX["lat_min"] <= lat <= BBOX["lat_max"], f"{sid} lat outside bbox"
        assert BBOX["lon_min"] <= lon <= BBOX["lon_max"], f"{sid} lon outside bbox"


def test_reflectivity_key_contains_date_and_time():
    t = datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc)
    k = mrms_reflectivity_key(t)
    assert "20261216" in k
    assert "150000" in k
    assert REFLECTIVITY_PRODUCT in k
    assert k.endswith(".grib2.gz")


def test_reflectivity_key_template_shape():
    """Template keys must include yyyymmdd, hhmmss, and product."""
    assert "{yyyymmdd}" in REFLECTIVITY_KEY_TEMPLATE
    assert "{hhmmss}" in REFLECTIVITY_KEY_TEMPLATE
    assert "{product}" in REFLECTIVITY_KEY_TEMPLATE


def test_product_name_has_elevation_suffix():
    """Probe (PR #95, 2026-12-16) showed no-suffix path is empty and
    _00.50 is populated. The product constant must carry the suffix."""
    assert REFLECTIVITY_PRODUCT.endswith("_00.50")


def test_prefix_includes_product_and_date():
    t = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    p = mrms_reflectivity_prefix(t)
    assert p.startswith("CONUS/")
    assert REFLECTIVITY_PRODUCT in p
    assert p.endswith("20261215/")


def test_parse_mrms_key_timestamp_roundtrip():
    """Parse a real listing key format."""
    k = ("CONUS/MergedReflectivityQCComposite_00.50/20261215/"
         "MRMS_MergedReflectivityQCComposite_00.50_20261215-123045.grib2.gz")
    ts = parse_mrms_key_timestamp(k)
    assert ts == datetime(2026, 12, 15, 12, 30, 45, tzinfo=timezone.utc)


def test_parse_mrms_key_timestamp_bad_key_returns_none():
    assert parse_mrms_key_timestamp("CONUS/garbage.txt") is None
    assert parse_mrms_key_timestamp("") is None


def test_pick_nearest_key_returns_closest_within_slack():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    keys = [
        ("a", base - timedelta(seconds=200)),
        ("b", base + timedelta(seconds=37)),   # closest
        ("c", base + timedelta(seconds=180)),
    ]
    result = pick_nearest_key(keys, base, max_slack_seconds=300)
    assert result == "b"


def test_pick_nearest_key_returns_none_if_all_outside_slack():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    keys = [
        ("a", base - timedelta(seconds=400)),
        ("b", base + timedelta(seconds=500)),
    ]
    result = pick_nearest_key(keys, base, max_slack_seconds=300)
    assert result is None


def test_pick_nearest_key_empty_list():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert pick_nearest_key([], base, max_slack_seconds=300) is None

"""Tests for mrms_hourly.py — pure logic only (no S3 calls)."""

from datetime import datetime, timezone

from backtest.mrms_hourly import mrms_s3_key, KEY_TEMPLATE, BUCKET


def test_bucket_is_noaa_mrms():
    assert BUCKET == "noaa-mrms-pds"


def test_key_template_contains_pass2_and_timestamps():
    assert "Pass2" in KEY_TEMPLATE
    assert "{yyyymmdd}" in KEY_TEMPLATE
    assert "{hhmmss}" in KEY_TEMPLATE
    assert KEY_TEMPLATE.endswith(".grib2.gz")


def test_s3_key_for_a_known_hour():
    # Nov 1 2026, 12 UTC
    t = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
    k = mrms_s3_key(t)
    assert "20261101" in k
    assert "120000" in k
    assert "CONUS/MultiSensor_QPE_01H_Pass2_00.00/" in k


def test_s3_key_always_top_of_hour_hhmmss():
    """Minute/second components are not used — MRMS publishes at the
    top of every hour; we floor the timestamp before formatting."""
    t = datetime(2026, 11, 1, 12, 37, 42, tzinfo=timezone.utc)
    k = mrms_s3_key(t.replace(minute=0, second=0))
    assert "120000" in k


def test_s3_key_different_dates_produce_different_keys():
    t1 = datetime(2026, 11, 1, 6, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 11, 2, 6, 0, 0, tzinfo=timezone.utc)
    assert mrms_s3_key(t1) != mrms_s3_key(t2)

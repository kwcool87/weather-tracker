"""Tests for GEFS archive definitions in archive_fetch.py."""

import pytest

from backtest.archive_fetch import GEFS_MEAN, MODELS, gefs_member_archive


def test_gefs_mean_bucket_and_key():
    assert GEFS_MEAN.bucket == "noaa-gefs-pds"
    assert "geavg" in GEFS_MEAN.key_template
    assert GEFS_MEAN.cycles == (0, 6, 12, 18)


def test_gefs_mean_in_models_registry():
    assert "gefs_mean" in MODELS
    assert MODELS["gefs_mean"] is GEFS_MEAN


def test_gefs_member_control():
    a = gefs_member_archive("gec00")
    assert a.name == "gefs_gec00"
    assert a.bucket == "noaa-gefs-pds"
    assert "gec00" in a.key_template


def test_gefs_member_perturbed():
    a = gefs_member_archive("gep05")
    assert a.name == "gefs_gep05"
    assert "gep05" in a.key_template


def test_gefs_member_rejects_bogus():
    with pytest.raises(ValueError, match="unknown GEFS member"):
        gefs_member_archive("gep99")
    with pytest.raises(ValueError, match="unknown GEFS member"):
        gefs_member_archive("gec01")
    with pytest.raises(ValueError, match="unknown GEFS member"):
        gefs_member_archive("")


def test_gefs_member_key_substitution():
    a = gefs_member_archive("gep03")
    k = a.key_template.format(yyyymmdd="20261115", cycle=6, fxx=24)
    assert "gefs.20261115/06/atmos/pgrb2ap5" in k
    assert "gep03.t06z.pgrb2a.0p50.f024" in k


def test_gefs_member_valid_range():
    # 30 perturbed members plus control = 31 members
    for i in range(1, 31):
        a = gefs_member_archive(f"gep{i:02d}")
        assert a.name.endswith(f"gep{i:02d}")
    # gec00 valid
    a = gefs_member_archive("gec00")
    assert a.name.endswith("gec00")
    # gep00 NOT valid (perturbed starts at gep01)
    with pytest.raises(ValueError):
        gefs_member_archive("gep00")

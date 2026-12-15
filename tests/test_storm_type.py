"""Tests for storm_type.py."""

from backtest.storm_type import classify_regime


def test_classify_winter():
    # Cold mean temp → WINTER regardless of other variables
    stats = {"temp_mean_f": 28.0, "cape_max": 2000.0, "pwat_max_mm": 20.0,
             "wind_max": 5.0, "temp_max_f": 32.0, "temp_min_f": 24.0}
    assert classify_regime(stats) == "WINTER"


def test_classify_tropical():
    # High PWAT + CAPE
    stats = {"temp_mean_f": 75.0, "cape_max": 1200.0, "pwat_max_mm": 55.0,
             "wind_max": 4.0, "temp_max_f": 85.0, "temp_min_f": 70.0}
    assert classify_regime(stats) == "TROPICAL"


def test_classify_organized_convective():
    # High CAPE + high wind
    stats = {"temp_mean_f": 68.0, "cape_max": 2500.0, "pwat_max_mm": 35.0,
             "wind_max": 12.0, "temp_max_f": 75.0, "temp_min_f": 62.0}
    assert classify_regime(stats) == "ORG_CONVECT"


def test_classify_isolated_convective():
    # High CAPE + weak wind
    stats = {"temp_mean_f": 72.0, "cape_max": 1800.0, "pwat_max_mm": 40.0,
             "wind_max": 4.0, "temp_max_f": 82.0, "temp_min_f": 65.0}
    assert classify_regime(stats) == "ISOL_CONVECT"


def test_classify_frontal():
    # Strong wind + large temp range → FRONTAL
    stats = {"temp_mean_f": 55.0, "cape_max": 200.0, "pwat_max_mm": 25.0,
             "wind_max": 15.0, "temp_max_f": 65.0, "temp_min_f": 42.0}
    assert classify_regime(stats) == "FRONTAL"


def test_classify_stratiform_default():
    # Low CAPE, low wind, moderate temps
    stats = {"temp_mean_f": 50.0, "cape_max": 100.0, "pwat_max_mm": 20.0,
             "wind_max": 4.0, "temp_max_f": 55.0, "temp_min_f": 45.0}
    assert classify_regime(stats) == "STRATIFORM"


def test_classify_missing_temp_mean_defaults_to_stratiform():
    # If we can't determine temperature, fall back to stratiform
    assert classify_regime({"cape_max": 5000.0}) == "STRATIFORM"


def test_classify_winter_wins_over_tropical():
    # Precedence: WINTER should beat TROPICAL even if PWAT and CAPE high
    stats = {"temp_mean_f": 20.0, "cape_max": 1200.0, "pwat_max_mm": 60.0,
             "wind_max": 4.0, "temp_max_f": 25.0, "temp_min_f": 15.0}
    assert classify_regime(stats) == "WINTER"


def test_classify_tropical_wins_over_org_convect():
    # Both tropical criteria met and org-convect criteria met: tropical wins
    # (encoded in the order of if-statements)
    stats = {"temp_mean_f": 78.0, "cape_max": 2000.0, "pwat_max_mm": 55.0,
             "wind_max": 12.0, "temp_max_f": 85.0, "temp_min_f": 72.0}
    assert classify_regime(stats) == "TROPICAL"


def test_classify_frontal_requires_both_wind_and_temp_range():
    # Strong wind but small temp range → NOT frontal (and no other criteria met)
    stats = {"temp_mean_f": 50.0, "cape_max": 100.0, "pwat_max_mm": 20.0,
             "wind_max": 15.0, "temp_max_f": 52.0, "temp_min_f": 48.0}
    assert classify_regime(stats) == "STRATIFORM"
    # Large temp range but low wind → NOT frontal
    stats = {"temp_mean_f": 50.0, "cape_max": 100.0, "pwat_max_mm": 20.0,
             "wind_max": 4.0, "temp_max_f": 65.0, "temp_min_f": 42.0}
    assert classify_regime(stats) == "STRATIFORM"

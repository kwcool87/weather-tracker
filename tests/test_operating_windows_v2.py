"""Regression tests for backtest/operating_windows_v2.py."""
from __future__ import annotations

import math
import pytest

from backtest.operating_windows_v2 import (
    _sigmoid,
    _fit_logistic_l2,
    _variant_key,
    VARIANTS,
    HORIZONS_H,
    HIGH_CONF_DRY,
    MISSED_OPP_THRESHOLD,
    MIN_TRAIN_SAMPLES,
)


def test_variant_key_matches_canonical_names():
    for N in (1, 2, 6):
        assert _variant_key("hrrr", N) == f"p_dry_hrrr_{N}h"
        assert _variant_key("persistence", N) == f"p_dry_persistence_{N}h"
        assert _variant_key("hrrr_cal", N) == f"p_dry_hrrr_cal_{N}h"
        assert _variant_key("blend_equal", N) == f"p_dry_blend_equal_{N}h"
        assert _variant_key("blend_cal_pers", N) == f"p_dry_blend_cal_pers_{N}h"


def test_variant_key_rejects_unknown():
    with pytest.raises(KeyError):
        _variant_key("nope", 1)


def test_variants_has_both_baselines_and_experimentals():
    """Must include hrrr (baseline) and at least one experimental variant."""
    assert "hrrr" in VARIANTS
    assert "persistence" in VARIANTS
    assert "hrrr_cal" in VARIANTS


def test_horizons_covers_directive_mandated_set():
    """Directive: 1, 2, 4, 6, 8, 12 hours."""
    for h in (1, 2, 4, 6, 8, 12):
        assert h in HORIZONS_H


def test_high_conf_dry_and_missed_opp_thresholds():
    """High-conf = 0.9; missed-opportunity = < 0.5 when obs was dry."""
    assert HIGH_CONF_DRY >= 0.9
    assert MISSED_OPP_THRESHOLD <= 0.5


def test_sigmoid_at_zero_is_half():
    assert abs(_sigmoid(0.0) - 0.5) < 1e-6


def test_sigmoid_saturates_at_extremes():
    assert _sigmoid(20) > 0.9999
    assert _sigmoid(-20) < 0.0001


def test_fit_logistic_l2_refuses_too_few():
    X = [[1.0, 2.0]] * 10
    y = [0] * 10
    with pytest.raises(RuntimeError, match="logistic requires"):
        _fit_logistic_l2(X, y)


def test_fit_logistic_l2_learns_clear_signal():
    """Feature 0 high → dry (y=1); feature 0 low → wet (y=0)."""
    X = []
    y = []
    for i in range(100):
        v = (i - 50) / 25.0
        X.append([v, 0.0])
        y.append(1 if v > 0 else 0)
    w, b = _fit_logistic_l2(X, y, l2=0.01, epochs=300)
    assert w[0] > 0.5  # positive weight on signal


def test_min_train_samples_matches_module_constant():
    """Keep in sync with other modules so safeguards align."""
    assert MIN_TRAIN_SAMPLES == 50

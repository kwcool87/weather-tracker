"""
Regression tests for backtest/precip_metrics.py.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import precip_metrics as pm


# ───── deterministic ──────────────────────────────────────────────────

def test_mae_basic():
    assert pm.mae([0.0, 0.5, 1.0], [0.0, 0.0, 0.5]) == (0 + 0.5 + 0.5) / 3


def test_mae_ignores_none():
    assert pm.mae([0.0, None, 1.0], [0.0, 0.5, 0.5]) == 0.5 / 2


def test_bias_signed():
    """Sum of signed errors / n."""
    assert pm.bias([1.0, 2.0], [0.5, 1.5]) == 0.5


# ───── contingency table / event skill ───────────────────────────────

def test_contingency_classifies_four_outcomes():
    #        hit  miss  false_alarm  correct_neg
    f = [0.5, 0.0, 0.5, 0.0]
    o = [0.5, 0.5, 0.0, 0.0]
    ct = pm.contingency_table(f, o, threshold=0.01)
    assert ct["hits"]         == 1
    assert ct["misses"]       == 1
    assert ct["false_alarms"] == 1
    assert ct["correct_neg"]  == 1
    assert ct["n"]            == 4


def test_pod_far_csi_match_manual_math():
    ct = {"hits": 6, "misses": 4, "false_alarms": 3, "correct_neg": 7, "n": 20}
    assert pm.pod(ct) == 6 / (6 + 4)
    assert pm.far(ct) == 3 / (6 + 3)
    assert pm.csi(ct) == 6 / (6 + 3 + 4)


def test_pod_nan_on_no_events():
    """If no events occurred, POD is undefined."""
    ct = {"hits": 0, "misses": 0, "false_alarms": 1, "correct_neg": 10, "n": 11}
    assert math.isnan(pm.pod(ct))


def test_threshold_is_strict():
    """threshold is a floor; equal-to-threshold is treated as dry."""
    f = [0.01]; o = [0.01]
    ct = pm.contingency_table(f, o, threshold=0.01)
    assert ct["correct_neg"] == 1, "0.01 should NOT count as > 0.01"


# ───── probabilistic ──────────────────────────────────────────────────

def test_brier_zero_when_perfect():
    assert pm.brier([0.0, 1.0, 1.0, 0.0], [0, 1, 1, 0]) == 0.0


def test_brier_matches_formula():
    # (0.5-1)² + (0.3-0)² = 0.25 + 0.09 = 0.34, mean = 0.17
    assert abs(pm.brier([0.5, 0.3], [1, 0]) - 0.17) < 1e-9


def test_reliability_diagram_shape():
    rows = pm.reliability_diagram([0.1, 0.3, 0.5, 0.7, 0.9],
                                   [0, 1, 1, 1, 1], n_bins=5)
    assert len(rows) == 5
    # First bin (p=0.1) has one sample, outcome 0 → observed_freq = 0
    first = next(r for r in rows if r["p_lo"] == 0)
    assert first["n"] == 1 and first["observed_freq"] == 0.0


# ───── hourly timing ──────────────────────────────────────────────────

def test_onset_hour_finds_first_nonzero():
    series = [0, 0, 0, 0.05, 0.03, 0]
    assert pm.onset_hour(series) == 3


def test_onset_hour_returns_none_if_dry():
    assert pm.onset_hour([0, 0, 0]) is None


def test_onset_hour_error_signed():
    """Forecast predicts 1 hour late → +1."""
    f = [0, 0, 0.1, 0.2]
    o = [0, 0.1, 0.2, 0.3]
    err = pm.onset_hour_error(f, o)
    assert err["error_hours"] == 1


def test_dry_window_longest():
    assert pm.dry_window_longest([0, 0, 0.5, 0, 0, 0, 0, 0.1]) == 4


# ───── cumulative-APCP differencing ──────────────────────────────────

def test_diff_cumulative_monotonic():
    cum = {1: 0.0, 2: 0.2, 3: 0.3, 4: 0.3, 5: 0.5}
    hourly = pm.diff_cumulative(cum)
    assert hourly == {1: 0.0, 2: 0.2, 3: pm.diff_cumulative(cum)[3], 4: 0.0, 5: 0.2}
    assert abs(hourly[3] - 0.1) < 1e-9


def test_diff_cumulative_handles_gap():
    """A gap in fxx should produce a None for the first hour after."""
    cum = {1: 0.0, 2: 0.1, 5: 0.5}    # missing 3, 4
    hourly = pm.diff_cumulative(cum)
    assert hourly[1] == 0.0
    assert hourly[2] == 0.1
    assert hourly[5] is None     # can't attribute accumulation to a specific hour


def test_diff_cumulative_handles_slight_decrease():
    """Interp-boundary noise shouldn't produce negative increments."""
    cum = {1: 0.5, 2: 0.49}
    hourly = pm.diff_cumulative(cum)
    assert hourly[2] == 0.0

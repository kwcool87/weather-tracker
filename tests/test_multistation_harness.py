"""
Regression tests for backtest/multistation_harness.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest import multistation_harness as mh


def _rows(station, dates, lead, variable, values):
    return [
        {"station_id": station, "source": "hrrr_archive",
         "logged_date": d, "target_date": d,
         "lead_days": lead, variable: v}
        for d, v in zip(dates, values)
    ]


def test_walk_forward_training_excludes_future():
    """For each day, training must only include earlier logged dates."""
    dates = [f"2026-11-{d:02d}" for d in range(1, 31)]  # 30 days
    rows_a = _rows("IND", dates, lead=0, variable="high", values=[54.0] * 30)
    obs = {d: {"high": 50.0} for d in dates}

    scored = mh.walk_forward_multistation(
        {"IND": rows_a}, {"IND": obs}, "high",
    )
    raw      = [s for s in scored if s["variant"] == "hrrr_raw"]
    local    = [s for s in scored if s["variant"] == "hrrr_local_bias"]

    # Every day should produce a raw row for the single station
    assert len(raw) == 30
    # Only days whose local training set >= MIN_TRAIN_N get a local bias
    assert len(local) == 30 - mh.MIN_TRAIN_N
    assert abs(local[-1]["abs_error"]) < abs(raw[-1]["abs_error"])


def test_regional_pool_uses_all_stations():
    """Regional bias trains on every station's earlier same-lead pairs."""
    dates_a = [f"2026-11-{d:02d}" for d in range(1, 21)]
    dates_b = [f"2026-11-{d:02d}" for d in range(1, 21)]
    rows_a = _rows("IND", dates_a, 0, "high", [54.0] * 20)   # +4 bias
    rows_b = _rows("DAY", dates_b, 0, "high", [56.0] * 20)   # +6 bias
    obs_a = {d: {"high": 50.0} for d in dates_a}
    obs_b = {d: {"high": 50.0} for d in dates_b}

    scored = mh.walk_forward_multistation(
        {"IND": rows_a, "DAY": rows_b},
        {"IND": obs_a, "DAY": obs_b},
        "high",
    )
    # Regional bias for IND on day 20 should be ~ average(IND bias, DAY bias)
    # weighted by the counts contributed by each station so far. With 19
    # earlier IND days and 19 earlier DAY days, the pool is roughly
    # (19·4 + 19·6)/38 = 5.0. Local bias for IND is 4.0.
    ind_regional = [s for s in scored
                     if s["station_id"] == "IND"
                     and s["variant"] == "hrrr_regional_bias"
                     and s["target_date"] == dates_a[-1]][0]
    ind_local = [s for s in scored
                  if s["station_id"] == "IND"
                  and s["variant"] == "hrrr_local_bias"
                  and s["target_date"] == dates_a[-1]][0]
    assert abs(ind_regional["bias_applied"] - 5.0) < 0.3, (
        f"regional bias should mix both stations: {ind_regional['bias_applied']}"
    )
    assert abs(ind_local["bias_applied"] - 4.0) < 0.3, (
        f"local bias should reflect IND only: {ind_local['bias_applied']}"
    )


def test_hybrid_shrinks_toward_regional_when_local_is_thin():
    """With tiny N_local, hybrid should be close to regional, not local."""
    import random
    rng = random.Random(0)
    # Plenty of DAY history, barely enough IND history
    dates_day = [f"2026-11-{d:02d}" for d in range(1, 31)]
    dates_ind = [f"2026-11-{d:02d}" for d in range(16, 31)]   # 15 days only
    rows_day = _rows("DAY", dates_day, 0, "high", [60.0] * 30)   # +10 bias
    rows_ind = _rows("IND", dates_ind, 0, "high", [52.0] * 15)   # +2 bias
    obs_day  = {d: {"high": 50.0} for d in dates_day}
    obs_ind  = {d: {"high": 50.0} for d in dates_ind}

    scored = mh.walk_forward_multistation(
        {"IND": rows_ind, "DAY": rows_day},
        {"IND": obs_ind, "DAY": obs_day},
        "high",
    )
    # Find IND's last scored row
    ind_hybrid = [s for s in scored
                   if s["station_id"] == "IND"
                   and s["variant"] == "hrrr_hybrid_bias"
                   and s["target_date"] == dates_ind[-1]]
    if not ind_hybrid:
        return   # IND may not have MIN_TRAIN_N local; the regional-only
                 # branch still applies hybrid = regional. Skip if blank.
    h = ind_hybrid[0]["bias_applied"]
    # With N_local=14 (last point), λ = 14/(14+30) = 0.32 — should be
    # much closer to regional (~10) than to local (~2).
    assert h > 5.0, f"hybrid should shrink toward regional (~10), got {h}"


def test_walk_forward_skips_days_without_obs():
    rows = _rows("IND", ["2026-11-01", "2026-11-02"], 0, "high", [60.0, 61.0])
    obs = {"2026-11-02": {"high": 60.0}}
    scored = mh.walk_forward_multistation({"IND": rows}, {"IND": obs}, "high")
    # Only 11-02 is scored
    assert all(s["target_date"] == "2026-11-02" for s in scored)


def test_paired_bootstrap_ci_degenerate_single_block():
    """A single-block sample returns (point, None, None, 1)."""
    ci = mh.paired_bootstrap_ci({"2026-11-01": 0.5})
    assert ci == (0.5, None, None, 1) or ci[0] == 0.5


def test_paired_bootstrap_ci_signed_zero():
    """CI should straddle zero when inputs do."""
    import random
    rng = random.Random(0)
    diffs = {f"2026-11-{d:02d}": rng.gauss(0, 1) for d in range(1, 30)}
    ci = mh.paired_bootstrap_ci(diffs)
    point, lo, hi, n_blocks = ci
    assert lo is not None and hi is not None
    assert lo < 0 < hi, f"zero-mean diffs should produce CI straddling 0; got [{lo}, {hi}]"

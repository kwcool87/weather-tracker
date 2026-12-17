"""Freeze hrrr_cal operating-window logistic models for live issuance.

Directive #7: "Begin issuing calibrated agricultural operating-window
forecasts ... as separately identified experimental variants."

Reads TRAIN partition, fits one 2-feature logistic (p_dry_hrrr,
log_hrrr_precip) per horizon in HORIZONS_H, writes coefficients to
backtest/frozen_operating_window_models.json.

Can be re-run to refresh models as more TRAIN data accumulates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from backtest.operating_windows_v2 import (
    build_samples,
    HORIZONS_H,
    _fit_logistic_l2,
    MIN_TRAIN_SAMPLES,
)
from backtest.scientific_verification import (
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    IntegrityError,
)

ROOT = Path(__file__).resolve().parent.parent
FROZEN_PATH = ROOT / "backtest" / "frozen_operating_window_models.json"


def freeze() -> dict:
    samples = build_samples()
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[freeze-opwin] integrity failed: {e}")
        return {}

    train = [s for s in samples if s.partition == "TRAIN"]
    require_no_holdout(train)
    require_min_train(train, MIN_TRAIN_SAMPLES, context="freeze_operating_window")

    frozen: Dict[str, dict] = {}
    for N in HORIZONS_H:
        key_p = f"p_dry_hrrr_{N}h"
        key_logp = f"log_hrrr_precip_{N}h"
        viable = [s for s in train if key_p in s.predictions]
        if len(viable) < MIN_TRAIN_SAMPLES:
            frozen[f"{N}h"] = {"skip_reason": f"only {len(viable)} TRAIN"}
            continue
        X = [[s.predictions[key_p], s.predictions[key_logp]] for s in viable]
        y = [1 if s.meta["obs_dry_per_horizon"].get(f"dry_{N}h") else 0
              for s in viable]
        if sum(y) == 0 or sum(y) == len(y):
            frozen[f"{N}h"] = {"skip_reason": "degenerate labels"}
            continue
        w, b = _fit_logistic_l2(X, y, l2=0.1)
        frozen[f"{N}h"] = {
            "n_train":       len(viable),
            "feature_names": ["p_dry_hrrr", "log_hrrr_precip"],
            "weights":       w,
            "bias":          b,
            "notes":         "HRRR_cal (PR #152): calibrated P(dry over next N hours)",
        }

    out = {
        "horizons_h":          list(HORIZONS_H),
        "algorithm_version":   "op_win_hrrr_cal_v1",
        "dry_threshold_in":    0.01,
        "features":            ["p_dry_hrrr", "log_hrrr_precip"],
        "trained_from":        "backtest/operating_windows_v2.py build_samples() TRAIN partition",
        "per_horizon":         frozen,
    }
    FROZEN_PATH.write_text(json.dumps(out, indent=2))
    print(f"[freeze-opwin] wrote {FROZEN_PATH.name}")
    for h, f in frozen.items():
        if "skip_reason" in f:
            print(f"  {h}: SKIP ({f['skip_reason']})")
            continue
        print(f"  {h}: n_train={f['n_train']}  weights={[round(w, 3) for w in f['weights']]}  bias={f['bias']:.3f}")
    return out


if __name__ == "__main__":
    freeze()

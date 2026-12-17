"""Freeze Integrated Engine V1 CSG + two-stage coefficients.

Directive #4 — Integrated Engine V1 prospective issuance needs
serializable component coefficients. Spatial component is already
serialized (frozen_rich_spatial_models.json); this module freezes
the CSG EMOS v2 and two-stage coefficients fit on TRAIN.

Writes backtest/frozen_engine_v1_components.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from backtest.two_stage_framework import (
    build_samples as two_stage_build_samples,
    fit_two_stage,
)
from backtest.csg_emos_v2 import _fit_csg_v2_coefficients
from backtest.integrated_engine_v1 import (
    build_samples,
    ENGINE_VERSION,
    COMPONENT_VERSIONS,
)
from backtest.scientific_verification import (
    require_integrity_ok,
    require_min_train,
    require_no_holdout,
    IntegrityError,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "backtest" / "frozen_engine_v1_components.json"


def freeze() -> dict:
    samples = build_samples()
    try:
        require_integrity_ok(samples)
    except IntegrityError as e:
        print(f"[freeze-engine] integrity failed: {e}")
        return {}

    train = [s for s in samples if s.partition == "TRAIN"]
    require_no_holdout(train)
    require_min_train(train, 50, context="freeze_engine_v1_components")

    print("[freeze-engine] fitting two-stage on TRAIN…")
    ts_coefs = fit_two_stage(train)
    print(f"[freeze-engine] two-stage n_train={ts_coefs['n_train']} "
           f"n_wet_train={ts_coefs['n_wet_train']}")

    print("[freeze-engine] fitting CSG v2 on TRAIN…")
    csg_coefs = _fit_csg_v2_coefficients(
        [s.predictions for s in train],
        [s.observed for s in train],
    )
    print(f"[freeze-engine] CSG v2 coefs: {csg_coefs}")

    out = {
        "engine_version":      ENGINE_VERSION,
        "component_versions":  COMPONENT_VERSIONS,
        "n_train_samples":     len(train),
        "two_stage": {
            "stage1_w":       ts_coefs["stage1_w"],
            "stage1_b":       ts_coefs["stage1_b"],
            "stage2_w":       ts_coefs["stage2_w"],
            "stage2_b":       ts_coefs["stage2_b"],
            "stage2_res_std": ts_coefs["stage2_res_std"],
            "n_wet_train":    ts_coefs["n_wet_train"],
            "feature_names":  ["log_ens_mean", "sqrt_ens_spread"],
        },
        "csg_emos_v2": {
            "a0":     csg_coefs[0],
            "a1":     csg_coefs[1],
            "b0":     csg_coefs[2],
            "b1":     csg_coefs[3],
            "delta":  0.5,
            "feature_names": ["sqrt_ens_mean", "ens_spread"],
        },
        "spatial_models_src":   "backtest/frozen_rich_spatial_models.json",
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"[freeze-engine] wrote {OUT_PATH.name}")
    return out


if __name__ == "__main__":
    freeze()

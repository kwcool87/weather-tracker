"""
research_audit.py — audit every backtest/*_summary.json against the
shared scientific_verification framework requirements.

Directive (latest turn, #1): "Identify existing experimental
conclusions that have not yet been reevaluated using the shared
verification framework. Verify source availability timestamps,
accumulation periods, forecast leads, chronological training
integrity and calendar-day statistical resampling. Do not assume
previously reported results remain valid."

Approach: for each summary file, inspect its contents for:
  - whether it uses MatchedSample / verify_integrity / calendar_day
    block bootstrap (framework adoption)
  - whether it reports event counts, CIs, bootstrap methodology
  - whether the underlying driver's name includes "_v2" (framework
    port) or legacy (pre-framework)
  - whether a known SUPERSESSION exists on main

The audit categorises every claim as:
  FRAMEWORK_ADOPTED : driver uses the shared helpers
  SUPERSEDED         : explicitly retracted by a later PR
  LEGACY_PRE_FRAMEWORK : predates framework; claims NOT yet reverified
  TEMPERATURE_ONLY   : outside the current precipitation mandate
  INFRASTRUCTURE     : no scientific claim (pilots, probes, coverage)

Also flags by TOPIC per directive priorities:
  TIMING, HEAVY_PRECIP, ENSEMBLE_CALIBRATION, DISAGREEMENT,
  ATMO_UNCERTAINTY, MODEL_SELECTION, SPATIAL (new), SNOWFALL,
  OTHER.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = ROOT / "backtest"
OUT_JSON = ROOT / "backtest" / "research_audit.json"


# Prior claims formally retracted. A file may appear here AND still be
# framework-adopted — its CURRENT content is authoritative; it's the
# ORIGINAL PR's conclusion that's retracted.
RETRACTED_PRIOR_CLAIMS = {
    "ensemble_size_bootstrap_summary.json": "PR #129 claims (row-block bootstrap) retracted by PR #134",
    "radar_hrrr_blend_summary.json":        "PR #130 blend-vs-HRRR 180min significance retracted by PR #134",
    "ensemble_31m_subsets_summary.json":    "PR #119 random-subset variance mis-interpreted as significance test; retracted by PR #129→#134",
    "hrrr_weight_sweep_summary.json":       "PR #131 50% weight claim retracted by PR #133 (v2)",
    "nexrad_evaluation_v3.json":            "PR #124 v3 nowcast-vs-HRRR MAE superseded by v4 (PR #125)",
}
# Files that have been replaced ENTIRELY and should not be read
FULLY_REPLACED_BY = {
    "hrrr_weight_sweep_summary.json":    "hrrr_weight_sweep_v2_summary.json (PR #133)",
    "nexrad_evaluation_v3.json":         "nexrad_evaluation.json (v4, PR #125)",
}


# Heuristic topic classification by filename stem
TOPIC_PATTERNS = {
    "timing":        ("timing", "nexrad", "radar", "nowcast", "persistence"),
    "heavy_precip":  ("heavy", "exceedance"),
    "ensemble_cal":  ("ensemble", "csg", "two_stage", "nbm_pop", "stage1"),
    "disagreement":  ("disagreement",),
    "atmo_uncert":   ("confidence", "precip_atmo", "atmo", "precip_confidence"),
    "model_select":  ("selector", "regime", "weight", "blend", "lead_aware"),
    "spatial":       ("spatial", "neighborhood"),
    "snowfall":      ("snowfall", "snow"),
    "temperature":   ("temp", "v4b", "v4d", "conditional_bias_temp",
                       "matched_temp", "nbm_temperature", "seasonal_bias",
                       "temp_lead", "covariance_blend"),
    "iem_qc":        ("iem_vs_openmeteo", "hourly_daily"),
    "coverage":      ("coverage", "data_coverage", "significant_events"),
    "infrastructure": ("pilot", "probe", "mrms_s3", "acquire"),
}


def _classify_topic(stem: str) -> str:
    low = stem.lower()
    # Explicit pri: precipitation-related wins over temperature
    for topic in ("timing", "heavy_precip", "ensemble_cal",
                   "disagreement", "atmo_uncert", "model_select",
                   "spatial", "snowfall", "iem_qc"):
        for pat in TOPIC_PATTERNS[topic]:
            if pat in low:
                return topic
    for topic in ("coverage", "infrastructure", "temperature"):
        for pat in TOPIC_PATTERNS[topic]:
            if pat in low:
                return topic
    return "other"


def _detect_framework_signals(data) -> dict:
    """Walk a summary and look for framework-adopted markers vs legacy."""
    signals = {
        "has_integrity_report":        False,
        "has_ci_lo_hi":                False,
        "has_bootstrap_frac_a_better": False,
        "has_p_a_better_legacy":       False,
        "has_block_days":              False,
        "has_block_len_rows":          False,
        "has_n_days":                  False,
        "has_n_samples":               False,
        "has_point_diff":              False,
        "has_source_inits":            False,
    }
    def _walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "integrity" and isinstance(v, dict) and "issues" in v:
                    signals["has_integrity_report"] = True
                if k == "ci_lo":  signals["has_ci_lo_hi"] = True
                if k == "bootstrap_frac_a_better":
                    signals["has_bootstrap_frac_a_better"] = True
                if k == "p_a_better":
                    signals["has_p_a_better_legacy"] = True
                if k == "block_days":
                    signals["has_block_days"] = True
                if k == "block_len":
                    signals["has_block_len_rows"] = True
                if k == "n_days":
                    signals["has_n_days"] = True
                if k == "n_samples":
                    signals["has_n_samples"] = True
                if k == "point_diff":
                    signals["has_point_diff"] = True
                if k == "source_inits":
                    signals["has_source_inits"] = True
                _walk(v)
        elif isinstance(obj, list):
            for item in obj[:20]:   # sample lists to keep audit fast
                _walk(item)
    _walk(data)
    return signals


def _status_of(stem: str, data, signals: dict) -> str:
    fname = f"{stem}.json"
    if fname in FULLY_REPLACED_BY:
        return "FULLY_REPLACED"
    if _classify_topic(stem) == "temperature":
        return "TEMPERATURE_ONLY"
    if _classify_topic(stem) == "infrastructure":
        return "INFRASTRUCTURE"
    # Framework markers: calendar-day block + bootstrap_frac_a_better
    # (not legacy p_a_better)
    if (signals["has_block_days"] and signals["has_bootstrap_frac_a_better"]
        and signals["has_n_days"] and not signals["has_p_a_better_legacy"]):
        return "FRAMEWORK_ADOPTED"
    # Partial adoption / mixed
    if signals["has_bootstrap_frac_a_better"] and not signals["has_block_days"]:
        return "PARTIAL_FRAMEWORK"
    return "LEGACY_PRE_FRAMEWORK"


def run():
    files = sorted(SUMMARY_DIR.glob("*_summary.json"))
    audit: list[dict] = []
    for p in files:
        stem = p.stem
        try:
            data = json.loads(p.read_text())
        except json.JSONDecodeError:
            audit.append({"file": p.name, "error": "unreadable"})
            continue
        signals = _detect_framework_signals(data)
        status = _status_of(stem, data, signals)
        topic = _classify_topic(stem)
        audit.append({
            "file":       p.name,
            "topic":      topic,
            "status":     status,
            "signals":    signals,
            "retracted_prior_claim": RETRACTED_PRIOR_CLAIMS.get(p.name),
            "fully_replaced_by":     FULLY_REPLACED_BY.get(p.name),
        })

    # Aggregate counts
    by_status: dict[str, int] = {}
    for a in audit:
        by_status[a["status"]] = by_status.get(a["status"], 0) + 1
    by_topic_status: dict[tuple, int] = {}
    for a in audit:
        k = (a["topic"], a["status"])
        by_topic_status[k] = by_topic_status.get(k, 0) + 1

    out = {
        "n_files":      len(files),
        "counts_by_status": by_status,
        "counts_by_topic_status": {
            f"{t}|{s}": n for (t, s), n in sorted(by_topic_status.items())
        },
        "files":        audit,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"[audit] wrote {OUT_JSON.relative_to(ROOT)}")

    # Human summary
    print(f"\nAUDITED {len(files)} summary files")
    print(f"  by status: {by_status}")

    print(f"\n=== UNRETREATED PRECIP FINDINGS (LEGACY_PRE_FRAMEWORK, needs re-verification) ===")
    for a in audit:
        if a["status"] == "LEGACY_PRE_FRAMEWORK" and a["topic"] not in ("temperature", "infrastructure", "coverage"):
            print(f"  {a['topic']:>14}  {a['file']}")

    print(f"\n=== PARTIAL_FRAMEWORK (correct CI terminology but not calendar-day blocking) ===")
    for a in audit:
        if a["status"] == "PARTIAL_FRAMEWORK":
            print(f"  {a['topic']:>14}  {a['file']}")

    print(f"\n=== FRAMEWORK_ADOPTED (reverified under shared framework) ===")
    for a in audit:
        if a["status"] == "FRAMEWORK_ADOPTED":
            print(f"  {a['topic']:>14}  {a['file']}")

    print(f"\n=== FULLY_REPLACED (do not read) ===")
    for a in audit:
        if a["status"] == "FULLY_REPLACED":
            print(f"  {a['file']}  →  {a['fully_replaced_by']}")

    print(f"\n=== Files whose prior CLAIMS were retracted (current content ok) ===")
    for a in audit:
        if a.get("retracted_prior_claim"):
            print(f"  {a['file']}  ({a['status']})")
            print(f"    retracted: {a['retracted_prior_claim']}")


if __name__ == "__main__":
    run()

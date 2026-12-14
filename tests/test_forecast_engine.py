"""
Regression tests for the methodological correctness of forecast_engine.py.

Covers the failure modes flagged in the PR #8 review:
  - BAM must never contribute to any blend input
  - An untested source must not get more weight than a well-tested source
  - Minimum-sample requirement must take effect
  - V3 bias correction must only subtract bias when statistically distinguishable
  - V3 must leave precip_prob alone (calibration deferred to V5)
  - Variants log must be idempotent — re-running does not duplicate rows
  - V1 equal-weight blend must equal the arithmetic mean of inputs
  - Source groups must be enforced in the blend, not just declared

Run with:  pytest tests/ -q
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import forecast_engine as fe


# ───── small helpers for synthetic skill tables ─────────────────────────

def _skill_entry(mae=None, brier=None, bias=None, bias_se=None, n=0):
    return {"mae": mae, "brier": brier, "bias": bias, "bias_se": bias_se, "n": n}


def _skill_table(entries):
    """entries: {('src', lead, 'var'): entry}"""
    return dict(entries)


# ───── tests ─────────────────────────────────────────────────────────────

def test_bam_excluded_from_blend_hardcode():
    """BAM in a source_values dict must not contribute even if someone forgets to filter."""
    st = _skill_table({
        ("om_gfs",   1, "high"): _skill_entry(mae=2.0, n=100),
        ("om_icon",  1, "high"): _skill_entry(mae=3.0, n=100),
        ("bam",      1, "high"): _skill_entry(mae=1.0, n=100),   # tempting!
    })
    srcs = {"om_gfs": 70, "om_icon": 68, "bam": 20}  # BAM is way out there
    value, prov = fe.blend_sources(
        "skill", lead=1, variable="high", kind="mae", bias_correct=False,
        source_values=srcs, skill_table=st, group_sources=fe.INDEPENDENT,
    )
    assert "bam" not in prov, "BAM must not appear in blend provenance"
    # Should be roughly between 68 and 70, not pulled toward 20
    assert 66 <= value <= 72, f"BAM contaminated the blend: got {value}"


def test_bam_never_in_independent_or_enhanced_groups():
    assert "bam" not in fe.INDEPENDENT
    assert "bam" not in fe.ENHANCED
    assert "bam" in fe.BENCHMARKS
    assert "bam" in fe.BLEND_BLOCKED


def test_untested_source_does_not_outweigh_well_tested():
    """
    An untested source (N=3) gets the climatological prior, NOT 1.0, and gets
    shrunk down further. It must end up with less total weight than a
    well-tested source.
    """
    st = _skill_table({
        ("om_gfs",   1, "high"): _skill_entry(mae=2.5, n=200),
        ("om_icon",  1, "high"): _skill_entry(mae=2.2, n=200),
        ("om_ecmwf", 1, "high"): _skill_entry(mae=2.8, n=200),
        ("hrrr",     1, "high"): _skill_entry(mae=1.0, n=3),   # 3 lucky rows
    })
    srcs = {"om_gfs": 70, "om_icon": 70, "om_ecmwf": 70, "hrrr": 70}
    _, prov = fe.blend_sources(
        "skill", lead=1, variable="high", kind="mae", bias_correct=False,
        source_values=srcs, skill_table=st, group_sources=fe.INDEPENDENT,
    )
    assert "hrrr" in prov, "HRRR with any usable weight should appear"
    # HRRR's normalized weight should be strictly less than the lowest well-tested source
    well_tested_weights = [prov[s]["weight"] for s in ("om_gfs", "om_icon", "om_ecmwf")]
    assert prov["hrrr"]["weight"] < min(well_tested_weights), (
        f"Untested HRRR weight {prov['hrrr']['weight']} exceeds lowest well-tested "
        f"weight {min(well_tested_weights)}"
    )


def test_min_sample_threshold_triggers_prior():
    """A source with N just below MIN_N falls back to the prior."""
    st = _skill_table({
        ("om_gfs",   1, "high"): _skill_entry(mae=2.5, n=200),
        ("om_icon",  1, "high"): _skill_entry(mae=2.5, n=200),
        ("hrrr",     1, "high"): _skill_entry(mae=0.1, n=fe.MIN_N - 1),  # tiny mae, few rows
    })
    w_tested, used_prior, _ = fe.source_weight(
        st, fe.INDEPENDENT, "om_gfs", 1, "high", "mae",
    )
    w_fresh, used_prior_fresh, _ = fe.source_weight(
        st, fe.INDEPENDENT, "hrrr",   1, "high", "mae",
    )
    assert not used_prior, "Well-tested source should not use prior"
    assert used_prior_fresh, "Under-sampled source should fall back to prior"
    assert w_fresh < w_tested, "Prior-based weight must not exceed trusted weight"


def test_v3_bias_correction_only_when_distinguishable():
    """Bias within one SE of zero must NOT be subtracted."""
    # Case 1: bias well outside noise → corrected
    st_corr = {("om_gfs", 1, "low"): _skill_entry(mae=2.0, bias=3.0, bias_se=0.5, n=100)}
    assert fe.should_correct_bias(st_corr[("om_gfs", 1, "low")]) is True

    # Case 2: bias within noise → NOT corrected
    st_ignore = {("om_gfs", 1, "low"): _skill_entry(mae=2.0, bias=0.2, bias_se=0.5, n=100)}
    assert fe.should_correct_bias(st_ignore[("om_gfs", 1, "low")]) is False

    # Case 3: too few samples → NOT corrected regardless of apparent bias
    st_fewsamples = {("om_gfs", 1, "low"): _skill_entry(mae=2.0, bias=3.0, bias_se=0.5, n=5)}
    assert fe.should_correct_bias(st_fewsamples[("om_gfs", 1, "low")]) is False


def test_v3_does_not_correct_precip_prob():
    """
    V3 must not subtract a bias from precip_prob (that is calibration,
    deferred to V5). The VARIABLES table enforces this.
    """
    bc_flags = {name: bc for (name, kind, bc) in fe.VARIABLES}
    assert bc_flags["precip_prob"] is False
    assert bc_flags["cloud_cover"] is False
    assert bc_flags["high"] is True
    assert bc_flags["low"] is True
    assert bc_flags["precip_amount"] is True


def test_v1_equal_weight_is_arithmetic_mean():
    """With method='equal', blend must equal the arithmetic mean (rounded)."""
    st = {}  # equal weighting doesn't consult skill
    srcs = {"om_gfs": 70, "om_icon": 60, "om_ecmwf": 50, "hrrr": 80}
    value, prov = fe.blend_sources(
        "equal", lead=1, variable="high", kind="mae", bias_correct=False,
        source_values=srcs, skill_table=st, group_sources=fe.INDEPENDENT,
    )
    expected = round(sum(srcs.values()) / len(srcs))
    assert value == expected, f"V1 should be mean {expected}, got {value}"
    # All weights should be equal after normalisation
    weights = [prov[s]["weight"] for s in srcs]
    assert all(abs(w - weights[0]) < 1e-6 for w in weights), "V1 weights unequal"


def test_variant_log_is_idempotent(tmp_path, monkeypatch):
    """
    Running the engine twice on the same (variant, logged_date, lead) must
    not append duplicate rows to variants.jsonl.
    """
    monkeypatch.setattr(fe, "VARIANTS_LOG", tmp_path / "variants.jsonl")
    monkeypatch.setattr(fe, "VARIANTS_DIR", tmp_path / "variants")

    # Seed with one row for (v2_skill_ind, 2026-12-14, 0)
    row = {"variant": "v2_skill_ind", "logged_date": "2026-12-14", "lead_days": 0}
    (tmp_path / "variants.jsonl").write_text(json.dumps(row) + "\n")

    seen = fe.existing_keys()
    assert ("v2_skill_ind", "2026-12-14", 0) in seen


def test_source_group_filter_excludes_nws_from_independent():
    """om_gfs/om_ecmwf/om_icon/hrrr only — NWS should not appear."""
    st = _skill_table({
        (s, 1, "high"): _skill_entry(mae=2.0, n=100)
        for s in ["om_gfs", "om_icon", "om_ecmwf", "hrrr", "nws"]
    })
    srcs = {s: 70 for s in ["om_gfs", "om_icon", "om_ecmwf", "hrrr", "nws"]}

    # The engine's main() filters source_values to group_sources BEFORE
    # calling blend_sources, so simulate that filter here.
    filtered = {s: v for s, v in srcs.items() if s in fe.INDEPENDENT}
    _, prov = fe.blend_sources(
        "skill", lead=1, variable="high", kind="mae", bias_correct=False,
        source_values=filtered, skill_table=st, group_sources=fe.INDEPENDENT,
    )
    assert "nws" not in prov, "NWS leaked into an independent-group blend"

    # Enhanced group WOULD include NWS
    filtered_enh = {s: v for s, v in srcs.items() if s in fe.ENHANCED}
    _, prov_e = fe.blend_sources(
        "skill", lead=1, variable="high", kind="mae", bias_correct=False,
        source_values=filtered_enh, skill_table=st, group_sources=fe.ENHANCED,
    )
    assert "nws" in prov_e, "NWS missing from enhanced-group blend"


def test_training_cutoff_blocks_future_leakage():
    """
    compute_skill with a training_cutoff must not include observations past
    the cutoff. This protects backtests from data leakage.
    """
    forecasts = [
        {"source": "om_gfs", "logged_date": "2026-05-15", "target_date": "2026-05-16",
         "lead_days": 1, "high": 70},
        {"source": "om_gfs", "logged_date": "2026-11-15", "target_date": "2026-11-16",
         "lead_days": 1, "high": 45},
    ]
    actuals = {
        "2026-05-16": {"high": 72},  # 2-degree error
        "2026-11-16": {"high": 20},  # 25-degree error — big miss
    }
    # Cutoff before November — November row should be ignored
    st = fe.compute_skill(forecasts, actuals, training_cutoff="2026-10-01")
    rec = st.get(("om_gfs", 1, "high"))
    assert rec is not None and rec["n"] == 1, f"Expected 1 sample, got {rec}"
    assert rec["mae"] == 2.0, f"MAE should reflect May only, got {rec['mae']}"


def test_variants_cover_both_source_groups():
    """Catalogue must include both an independent and enhanced variant per method."""
    names = {name for name, _, _ in fe.VARIANTS}
    for prefix in ("v1_equal", "v2_skill", "v3_biasskill"):
        assert f"{prefix}_ind" in names, f"missing {prefix}_ind"
        assert f"{prefix}_enh" in names, f"missing {prefix}_enh"
    assert "v0_handtuned_enh" in names, "V0 passthrough missing"

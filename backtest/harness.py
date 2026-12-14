"""
harness.py — walk-forward backtest for V1/V2/V3 against raw sources.

For each ISSUANCE date D in our existing forecasts.json:
  1. Compute the skill table using only data available at issuance time:
       - forecasts.json rows with target_date < D   (observations that
         would have been known at issuance — target observed strictly
         before D)
       - actuals.json entries with target_date < D
     Backfilled rows (`backfill: true`) are excluded so retroactively
     reconstructed forecasts do not leak into training.
  2. For every forecast row logged on D (every lead), apply the V1
     (equal-mean), V2 (skill-weighted) and V3 (skill-weighted + bias
     correction) blend formulas on the INDEPENDENT and ENHANCED source
     groups.
  3. Score each variant's output against actuals.json[target_date] when
     the observation exists, emitting (issuance D, target T, lead,
     variant, variable, forecast, observation, error) tuples.

Output:
  backtest/results.jsonl   — append-only; one row per (variant, D, T,
                             lead, variable). Immutable archive of every
                             backtest we have run, with full provenance.
  backtest/summary.json    — reduction: mean MAE / Brier / Hit@50 per
                             variant and per raw source over the backtest
                             window, for direct side-by-side comparison.

Nothing in this harness mutates forecasts.json / actuals.json. The
harness DOES NOT touch the live variants.jsonl log — production
issuances and backtest "what-ifs" are stored in different files.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

# Reuse the engine's blending primitives unchanged — a backtest that uses
# a different blender from production would be meaningless.
from forecast_engine import (
    INDEPENDENT, ENHANCED, BENCHMARKS, GROUPS, BLEND_BLOCKED,
    FIELD_QUARANTINE, VARIABLES,
    compute_skill, blend_sources,
    MIN_N, SHRINK_K, REG_MAE, REG_BRIER, ENGINE_VERSION,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG   = ROOT / "backtest" / "results.jsonl"
SUMMARY_PATH  = ROOT / "backtest" / "summary.json"

# What we replay. Same catalogue as production minus v0 (which is read
# from a daily snapshot rather than regenerable from history).
#
# Four-tuple now: (name, method, source_group, training_window_days).
# training_window_days = None means expanding window (use all history
# before cutoff). An integer N means use only the last N days of
# history relative to the issuance cutoff.
BACKTEST_VARIANTS = [
    ("v1_equal_ind",        "equal",              "independent",  None),
    ("v1_equal_enh",        "equal",              "enhanced",     None),
    ("v1b_equalbias_ind",   "equal_bias",         "independent",  None),
    ("v1b_equalbias_enh",   "equal_bias",         "enhanced",     None),
    ("v2_skill_ind",        "skill",              "independent",  None),
    ("v2_skill_enh",        "skill",              "enhanced",     None),
    ("v3_biasskill_ind",    "skill_bias",         "independent",  None),
    ("v3_biasskill_enh",    "skill_bias",         "enhanced",     None),
    ("v3m_medianbias_ind",  "skill_median_bias",  "independent",  None),
    ("v3m_medianbias_enh",  "skill_median_bias",  "enhanced",     None),
    ("v4_condbias_ind",     "skill_condbias",     "independent",  None),
    ("v4_condbias_enh",     "skill_condbias",     "enhanced",     None),
    # Rolling-window variants of V1b (our best-performing bias-corrected
    # variant on temperature). Testing the hypothesis that older
    # training data pollutes the current bias estimate.
    ("v1b_r30_ind",         "equal_bias",         "independent",  30),
    ("v1b_r60_ind",         "equal_bias",         "independent",  60),
    ("v1b_r90_ind",         "equal_bias",         "independent",  90),
    ("v1b_r30_enh",         "equal_bias",         "enhanced",     30),
    ("v1b_r60_enh",         "equal_bias",         "enhanced",     60),
    ("v1b_r90_enh",         "equal_bias",         "enhanced",     90),
]


def _iso_day_before(d: str) -> str:
    return (date.fromisoformat(d) - timedelta(days=1)).isoformat()


def iter_issuance_dates(forecasts):
    """Return every distinct logged_date, in ascending order."""
    return sorted({f["logged_date"] for f in forecasts})


def group_by_issuance(forecasts):
    """Return {logged_date: {lead_days: {source: row}}} with backfill rows excluded."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in forecasts:
        if r.get("backfill"):
            continue
        if r["source"] not in BENCHMARKS:
            continue
        out[r["logged_date"]][r["lead_days"]][r["source"]] = r
    return out


def run_backtest(forecasts, actuals, variants=BACKTEST_VARIANTS,
                 min_issuance_date=None, max_issuance_date=None):
    """
    Returns a list of result rows and writes them to RESULTS_LOG.
    Each row: {issuance, target, lead, variant, variable, forecast, observed, error, source_group, ...}
    """
    by_issuance = group_by_issuance(forecasts)
    issuance_dates = sorted(by_issuance.keys())
    if min_issuance_date:
        issuance_dates = [d for d in issuance_dates if d >= min_issuance_date]
    if max_issuance_date:
        issuance_dates = [d for d in issuance_dates if d <= max_issuance_date]

    RESULTS_LOG.parent.mkdir(exist_ok=True)
    # Write-truncate: a backtest run replaces its own output. (Not append:
    # successive runs of the same code must produce byte-identical output.)
    out_rows = []
    rows_written = 0
    with open(RESULTS_LOG, "w") as fp:
        for D in issuance_dates:
            # Issuance-time cutoff: observations and forecasts with
            # target_date STRICTLY BEFORE D are allowed in training. We
            # pass D-1 to compute_skill's inclusive cutoff.
            cutoff = _iso_day_before(D)
            # Build a training forecast set that also respects: forecasts
            # logged on or after D are not available at issuance time.
            training_forecasts = [
                f for f in forecasts
                if not f.get("backfill")
                and f["logged_date"] < D
                and f["source"] in BENCHMARKS
            ]
            training_actuals = {t: a for t, a in actuals.items() if t <= cutoff}
            if not training_actuals or not training_forecasts:
                continue
            # Cache a skill table per training-window-days value so we
            # only pay the compute_skill cost once per window per day.
            skill_cache = {}
            def _skill_for_window(window):
                if window not in skill_cache:
                    skill_cache[window] = compute_skill(
                        training_forecasts, training_actuals,
                        training_cutoff=cutoff,
                        training_window_days=window,
                    )
                return skill_cache[window]

            # For each forecast logged on D, apply each variant's blend.
            for lead, srcmap in by_issuance[D].items():
                target = next(iter(srcmap.values()))["target_date"]
                obs = actuals.get(target)
                if not obs:
                    continue   # cannot score what we cannot observe
                for variant_entry in variants:
                    # Backwards-compat: accept 3-tuple variants too.
                    if len(variant_entry) == 4:
                        variant_name, method, group_name, window = variant_entry
                    else:
                        variant_name, method, group_name = variant_entry
                        window = None
                    skill_table = _skill_for_window(window)
                    group = GROUPS[group_name]
                    src_vals = {s: srcmap[s] for s in group if s in srcmap}
                    group_rows = {s: srcmap[s] for s in group if s in srcmap}
                    for var, kind, bc in VARIABLES:
                        pv = {s: srcmap[s].get(var)
                              for s in src_vals
                              if srcmap[s].get(var) is not None}
                        val, _ = blend_sources(
                            method, lead, var, kind, bc, pv,
                            skill_table, group,
                            source_rows=group_rows,
                        )
                        if val is None:
                            continue
                        # Score it
                        if var == "precip_prob":
                            ap = obs.get("precip_amount")
                            if ap is None:
                                continue
                            observed = 1.0 if ap > 0.01 else 0.0
                            brier = ((val / 100.0) - observed) ** 2
                            hit   = 1 if ((1 if val >= 50 else 0) == observed) else 0
                            row = {
                                "variant":     variant_name,
                                "source_group": group_name,
                                "issuance":    D,
                                "target":      target,
                                "lead_days":   lead,
                                "variable":    var,
                                "forecast":    val,
                                "observed":    observed,
                                "brier":       brier,
                                "hit50":       hit,
                                "experimental_probability": True,
                                "engine_version": ENGINE_VERSION,
                            }
                        else:
                            av = obs.get(var)
                            if av is None:
                                continue
                            row = {
                                "variant":     variant_name,
                                "source_group": group_name,
                                "issuance":    D,
                                "target":      target,
                                "lead_days":   lead,
                                "variable":    var,
                                "forecast":    val,
                                "observed":    av,
                                "abs_error":   abs(val - av),
                                "signed_error": val - av,
                                "engine_version": ENGINE_VERSION,
                            }
                        fp.write(json.dumps(row) + "\n")
                        out_rows.append(row)
                        rows_written += 1

                # Also score the RAW sources on the same target so the
                # variant / raw comparison is apples-to-apples on the
                # same days.
                for src in BENCHMARKS:
                    r = srcmap.get(src)
                    if not r:
                        continue
                    for var, kind, _ in VARIABLES:
                        # Apply the quarantine to raw source scoring too.
                        if (src, var) in FIELD_QUARANTINE:
                            continue
                        fv = r.get(var)
                        if fv is None:
                            continue
                        if var == "precip_prob":
                            ap = obs.get("precip_amount")
                            if ap is None:
                                continue
                            observed = 1.0 if ap > 0.01 else 0.0
                            brier = ((fv / 100.0) - observed) ** 2
                            hit   = 1 if ((1 if fv >= 50 else 0) == observed) else 0
                            row = {
                                "variant":     src,
                                "source_group": "raw",
                                "issuance":    D,
                                "target":      target,
                                "lead_days":   lead,
                                "variable":    var,
                                "forecast":    fv,
                                "observed":    observed,
                                "brier":       brier,
                                "hit50":       hit,
                                "experimental_probability": True,
                            }
                        else:
                            av = obs.get(var)
                            if av is None:
                                continue
                            row = {
                                "variant":     src,
                                "source_group": "raw",
                                "issuance":    D,
                                "target":      target,
                                "lead_days":   lead,
                                "variable":    var,
                                "forecast":    fv,
                                "observed":    av,
                                "abs_error":   abs(fv - av),
                                "signed_error": fv - av,
                            }
                        fp.write(json.dumps(row) + "\n")
                        out_rows.append(row)
                        rows_written += 1

    print(f"Wrote {rows_written} backtest rows to {RESULTS_LOG}")
    return out_rows


# ───── summary ───────────────────────────────────────────────────────────

def _mean(xs): return sum(xs) / len(xs) if xs else None


def summarise(rows):
    """
    Produce per-(variant, variable, lead) summary of MAE / RMSE / Brier /
    Hit@50 / bias / N. Plus a pooled leaderboard across leads.
    """
    buckets = defaultdict(lambda: defaultdict(list))   # (variant, var, lead) -> metric lists
    pooled  = defaultdict(lambda: defaultdict(list))   # (variant, var)      -> metric lists

    for r in rows:
        key = (r["variant"], r["variable"], r["lead_days"])
        pkey = (r["variant"], r["variable"])
        if "abs_error" in r:
            buckets[key]["abs"].append(r["abs_error"])
            buckets[key]["signed"].append(r["signed_error"])
            pooled[pkey]["abs"].append(r["abs_error"])
            pooled[pkey]["signed"].append(r["signed_error"])
        if "brier" in r:
            buckets[key]["brier"].append(r["brier"])
            buckets[key]["hit50"].append(r["hit50"])
            pooled[pkey]["brier"].append(r["brier"])
            pooled[pkey]["hit50"].append(r["hit50"])

    def _finalize(d):
        out = {}
        if d.get("abs"):
            out["mae"]   = round(_mean(d["abs"]), 4)
            out["bias"]  = round(_mean(d["signed"]), 4)
            out["n"]     = len(d["abs"])
        if d.get("brier"):
            out["brier"] = round(_mean(d["brier"]), 4)
            out["hit50"] = round(100 * _mean(d["hit50"]), 2)
            out["n"]     = len(d["brier"])
        return out

    by_lead = defaultdict(lambda: defaultdict(dict))
    for (variant, var, lead), d in buckets.items():
        by_lead[variant][var][str(lead)] = _finalize(d)

    pooled_out = defaultdict(dict)
    for (variant, var), d in pooled.items():
        pooled_out[variant][var] = _finalize(d)

    return {"by_lead": {v: dict(by_lead[v]) for v in by_lead},
            "pooled":  {v: dict(pooled_out[v]) for v in pooled_out}}


# ───── main ──────────────────────────────────────────────────────────────

def main():
    forecasts = json.load(open(ROOT / "data" / "forecasts.json"))
    actuals   = json.load(open(ROOT / "data" / "actuals.json"))

    print(f"Backtest input: {len(forecasts)} forecasts, {len(actuals)} actuals "
          f"({min(actuals)} → {max(actuals)})")

    rows = run_backtest(forecasts, actuals)
    summary = summarise(rows)

    out = {
        "generated_at":    __import__("datetime").datetime.now().isoformat(),
        "engine_version":  ENGINE_VERSION,
        "n_backtest_rows": len(rows),
        "summary":         summary,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout report for CI
    print(f"\nTotal backtest rows: {len(rows)}")
    print(f"Variants scored:     {len(summary['pooled'])}")
    print(f"Summary written to:  {SUMMARY_PATH}")

    print("\n=== Pooled MAE — temperature high ===")
    pool_rows = []
    for v, vmap in summary["pooled"].items():
        hv = vmap.get("high")
        if hv and hv.get("mae") is not None:
            pool_rows.append((v, hv["mae"], hv["n"]))
    pool_rows.sort(key=lambda r: r[1])
    for v, mae, n in pool_rows[:12]:
        tag = "[var]" if v.startswith(("v1", "v2", "v3")) else "[raw]"
        print(f"  {tag} {v:<24} mae={mae:.3f}  n={n}")

    print("\n=== Pooled MAE — temperature low ===")
    pool_rows = []
    for v, vmap in summary["pooled"].items():
        hv = vmap.get("low")
        if hv and hv.get("mae") is not None:
            pool_rows.append((v, hv["mae"], hv["n"]))
    pool_rows.sort(key=lambda r: r[1])
    for v, mae, n in pool_rows[:12]:
        tag = "[var]" if v.startswith(("v1", "v2", "v3")) else "[raw]"
        print(f"  {tag} {v:<24} mae={mae:.3f}  n={n}")

    print("\n=== Pooled MAE — precip_amount ===")
    pool_rows = []
    for v, vmap in summary["pooled"].items():
        hv = vmap.get("precip_amount")
        if hv and hv.get("mae") is not None:
            pool_rows.append((v, hv["mae"], hv["n"]))
    pool_rows.sort(key=lambda r: r[1])
    for v, mae, n in pool_rows[:12]:
        tag = "[var]" if v.startswith(("v1", "v2", "v3")) else "[raw]"
        print(f"  {tag} {v:<24} mae={mae:.3f}  n={n}")

    print("\n=== Pooled Brier — precip_prob ===")
    pool_rows = []
    for v, vmap in summary["pooled"].items():
        hv = vmap.get("precip_prob")
        if hv and hv.get("brier") is not None:
            pool_rows.append((v, hv["brier"], hv["n"]))
    pool_rows.sort(key=lambda r: r[1])
    for v, b, n in pool_rows[:12]:
        tag = "[var]" if v.startswith(("v1", "v2", "v3")) else "[raw]"
        print(f"  {tag} {v:<24} brier={b:.3f}  n={n}")


if __name__ == "__main__":
    main()

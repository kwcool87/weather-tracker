"""
matched_compare.py — matched-sample head-to-head comparisons with
block-bootstrap confidence intervals.

Reads backtest/results.jsonl (produced by harness.py) and for each
(variable, lead) and each head-to-head pair (A vs B):

  1. Restrict to the set of (issuance, target) rows where BOTH A and B
     have a scored forecast. This is the matched sample.
  2. Compute paired differences in |error|: d_i = |A_i| - |B_i|.
  3. Block-bootstrap the mean of d: resample 7-day blocks with
     replacement 1000 times, recompute the block-averaged mean, and
     report the 2.5th and 97.5th percentiles as a 95% CI.

Block bootstrap is the standard answer to serial correlation in daily
weather errors — a Monday mild bust is correlated with Tuesday's. Using
blocks preserves the correlation structure within a block while still
giving a legitimate resample.

Independent-weather-event counts are reported as the number of distinct
7-day blocks represented in the matched sample. This is a conservative
upper bound on effective sample size.

Output: backtest/matched_compare.json with per-(variable, lead) tables
and a summary across leads. Plus a stdout report for CI.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "results.jsonl"
OUT_PATH    = ROOT / "backtest" / "matched_compare.json"

BLOCK_SIZE_DAYS = 7      # one week — captures most autocorrelation
N_BOOT = 1000            # resamples
RNG_SEED = 20261214      # deterministic


# ───── load ──────────────────────────────────────────────────────────────

def _load_results():
    """Return per-(variant, variable, lead) dict: {target_date: abs_error|brier}."""
    by_key = defaultdict(dict)  # (variant, var, lead) -> {target: metric}
    with open(RESULTS_LOG) as fp:
        for line in fp:
            r = json.loads(line)
            key = (r["variant"], r["variable"], r["lead_days"])
            if "abs_error" in r:
                by_key[key][r["target"]] = r["abs_error"]
            elif "brier" in r:
                by_key[key][r["target"]] = r["brier"]
    return by_key


def _primary_metric_for(var):
    return "brier" if var == "precip_prob" else "mae"


# ───── block bootstrap ───────────────────────────────────────────────────

def _blocks(dates, block_size=BLOCK_SIZE_DAYS):
    """Partition a sorted list of ISO dates into contiguous blocks of up to block_size days."""
    out = []
    if not dates:
        return out
    cur = [dates[0]]
    cur_start = date.fromisoformat(dates[0])
    for d in dates[1:]:
        if (date.fromisoformat(d) - cur_start).days >= block_size:
            out.append(cur)
            cur = [d]
            cur_start = date.fromisoformat(d)
        else:
            cur.append(d)
    out.append(cur)
    return out


def bootstrap_ci(d_per_date, n_boot=N_BOOT, seed=RNG_SEED):
    """
    d_per_date: dict target_date -> paired difference. Block-bootstrap
    the mean difference. Return (point, lo95, hi95, n_days, n_blocks).
    """
    dates = sorted(d_per_date.keys())
    if not dates:
        return None
    point = sum(d_per_date.values()) / len(d_per_date)
    blocks = _blocks(dates)
    n_blocks = len(blocks)
    if n_blocks < 2:
        return (round(point, 4), None, None, len(dates), n_blocks)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        # Resample blocks with replacement until we have ~same number of days
        total_needed = len(dates)
        bootstrapped_vals = []
        while len(bootstrapped_vals) < total_needed:
            b = rng.choice(blocks)
            bootstrapped_vals.extend(d_per_date[d] for d in b)
        bootstrapped_vals = bootstrapped_vals[:total_needed]
        boots.append(sum(bootstrapped_vals) / len(bootstrapped_vals))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return (round(point, 4), round(lo, 4), round(hi, 4), len(dates), n_blocks)


# ───── compare ───────────────────────────────────────────────────────────

def compare_pair(by_key, A, B, var, lead):
    """Return matched-sample CI for d = |A| - |B| at (var, lead)."""
    a_map = by_key.get((A, var, lead), {})
    b_map = by_key.get((B, var, lead), {})
    common = set(a_map.keys()) & set(b_map.keys())
    if not common:
        return None
    d_per_date = {d: a_map[d] - b_map[d] for d in common}
    stat = bootstrap_ci(d_per_date)
    if stat is None:
        return None
    point, lo, hi, n_days, n_blocks = stat
    return {
        "A": A, "B": B, "variable": var, "lead_days": lead,
        "metric": _primary_metric_for(var),
        "A_mean": round(sum(a_map[d] for d in common) / len(common), 4),
        "B_mean": round(sum(b_map[d] for d in common) / len(common), 4),
        "diff_point":   point,
        "diff_lo95":    lo,
        "diff_hi95":    hi,
        "n_days":       n_days,
        "n_blocks":     n_blocks,
        "significant":  (lo is not None and hi is not None
                         and ((lo > 0 and hi > 0) or (lo < 0 and hi < 0))),
    }


# ───── named comparisons ─────────────────────────────────────────────────

# Side-by-side pairs we care about. The research question is:
#   Does bias correction (V1b/V3) dominate skill weighting (V2)?
#   Does V3 beat raw providers on a matched sample?
#   Does enhanced (+ NWS) beat independent?
#   Does median bias (V3m) beat mean bias (V3)?

PAIRS = [
    # Bias-correction-vs-skill-weighting hypothesis
    ("v1_equal_ind",      "v1b_equalbias_ind"),
    ("v1_equal_ind",      "v2_skill_ind"),
    ("v1b_equalbias_ind", "v2_skill_ind"),
    ("v1b_equalbias_ind", "v3_biasskill_ind"),
    ("v2_skill_ind",      "v3_biasskill_ind"),
    # Mean vs median bias
    ("v3_biasskill_ind",  "v3m_medianbias_ind"),
    ("v3_biasskill_enh",  "v3m_medianbias_enh"),
    # CONDITIONAL vs unconditional bias
    ("v3_biasskill_ind",  "v4_condbias_ind"),
    ("v3_biasskill_enh",  "v4_condbias_enh"),
    ("v1b_equalbias_ind", "v4_condbias_ind"),
    ("v1b_equalbias_enh", "v4_condbias_enh"),
    # ROLLING vs expanding windows — this iteration's main question
    ("v1b_equalbias_ind", "v1b_r30_ind"),
    ("v1b_equalbias_ind", "v1b_r60_ind"),
    ("v1b_equalbias_ind", "v1b_r90_ind"),
    ("v1b_r30_ind",       "v1b_r90_ind"),
    ("v1b_equalbias_enh", "v1b_r30_enh"),
    ("v1b_equalbias_enh", "v1b_r60_enh"),
    ("v1b_equalbias_enh", "v1b_r90_enh"),
    # Independent vs enhanced (does NWS actually help?)
    ("v3_biasskill_ind",  "v3_biasskill_enh"),
    ("v4_condbias_ind",   "v4_condbias_enh"),
    # Named-benchmark comparisons
    ("v3_biasskill_enh",  "nws"),
    ("v4_condbias_enh",   "nws"),
    ("v4_condbias_ind",   "hrrr"),
    ("v4_condbias_ind",   "om_gfs"),
    ("v3_biasskill_ind",  "hrrr"),
    ("v3_biasskill_ind",  "om_gfs"),
    ("v3m_medianbias_ind","bam"),
    ("v1_equal_ind",      "bam"),
]


# ───── main ──────────────────────────────────────────────────────────────

VARS = ("high", "low", "precip_amount", "precip_prob")
LEADS = tuple(range(0, 8))


def main():
    by_key = _load_results()
    all_rows = []
    for var in VARS:
        for lead in LEADS:
            for A, B in PAIRS:
                row = compare_pair(by_key, A, B, var, lead)
                if row is None:
                    continue
                all_rows.append(row)

    # Also: for every variant, matched-sample comparison against all raw
    # sources at each (var, lead).
    raw_sources = ["nws", "om_gfs", "om_ecmwf", "om_icon", "hrrr", "bam"]
    variants = [v for v in {k[0] for k in by_key.keys()} if v.startswith(("v1", "v2", "v3"))]
    extra = []
    for var in VARS:
        for lead in LEADS:
            for V in variants:
                for R in raw_sources:
                    row = compare_pair(by_key, V, R, var, lead)
                    if row is None:
                        continue
                    extra.append(row)

    out = {
        "block_size_days": BLOCK_SIZE_DAYS,
        "n_boot":          N_BOOT,
        "seed":            RNG_SEED,
        "named_pairs":     all_rows,
        "variant_vs_raw":  extra,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout report — the questions that matter
    print(f"\n=== Named head-to-head comparisons (block-bootstrap 95% CI) ===")
    print(f"Block size: {BLOCK_SIZE_DAYS} days.  Resamples: {N_BOOT}.")
    print(f"diff = mean(|A error| - |B error|). Negative → A is BETTER.")
    print(f"'*' marks statistically significant difference at 95%.\n")

    def _fmt(row):
        sig = "*" if row["significant"] else " "
        def _f(x, width=7, prec=3):
            if x is None:
                return " " * (width - 1) + "—"
            return f"{x:+.{prec}f}"
        return (f"  {sig} lead={row['lead_days']}  "
                f"{row['A']:<22} vs {row['B']:<20} "
                f"diff {_f(row['diff_point'])} "
                f"[{_f(row['diff_lo95'])}, {_f(row['diff_hi95'])}] "
                f"(n_days={row['n_days']}, blocks={row['n_blocks']})")

    # Group by pair, show lead 0-3 (short-range where we have most data)
    for A, B in PAIRS:
        print(f"\n{A} vs {B}:")
        for var in ("high", "low", "precip_amount"):
            lines = [_fmt(r) for r in all_rows
                     if r["A"] == A and r["B"] == B
                     and r["variable"] == var and r["lead_days"] <= 4]
            if lines:
                print(f"  [{var}]")
                for ln in lines:
                    print(ln)

    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

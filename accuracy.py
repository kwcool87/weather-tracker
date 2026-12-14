"""
accuracy.py — persisted accuracy metrics for all sources and variants.

Produces data/accuracy.json with:

  - by_source     {source: {by_lead: {lead: {var: metrics}}, pooled: {var: metrics}}}
  - by_variant    same shape, for variants in data/variants.jsonl
  - leaderboard_pooled    {var: [labels sorted by primary metric]}  (descriptive)
  - leaderboard_matched   {var: {lead: [matched-sample comparison]}} (primary)

Matched-sample comparison restricts a per-variable, per-lead leaderboard
to target dates where EVERY contender in that comparison has a forecast
and an observation exists. This controls for the fact that different
sources cover different date ranges (BAM late 2026 only, HRRR 0-2 d
leads only, variants starting Dec 2026).

Caveats surfaced in-file and in the development report:
  - Precipitation probability sources are not strictly comparable
    (NWS: per-period; Open-Meteo: max hourly; BAM: product-defined).
    Brier is reported but marked `probability_definition_mismatch: true`.
  - HRRR daily high has a known aggregation bug upstream; HRRR high MAE
    is tagged `hrrr_high_bug_suspected: true` until fetch_hrrr is fixed.
  - Pooled numbers are descriptive; do not rank variants against
    historical providers using pooled stats alone.
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/Indiana/Indianapolis")

DATA_DIR     = Path("data")
VARIANTS_LOG = DATA_DIR / "variants.jsonl"
OUT_PATH     = DATA_DIR / "accuracy.json"

METRIC_FOR = {
    "high":          "mae",
    "low":           "mae",
    "precip_amount": "mae",
    "precip_prob":   "brier",
    "cloud_cover":   "mae",
}


def _mean(xs): return sum(xs) / len(xs) if xs else None
def _rmse(xs): return math.sqrt(sum(x*x for x in xs) / len(xs)) if xs else None


def _finalize(bucket):
    out = {}
    if bucket.get("abs"):
        out["mae"]  = round(_mean(bucket["abs"]), 4)
        out["rmse"] = round(_rmse(bucket["signed"]), 4)
        out["bias"] = round(_mean(bucket["signed"]), 4)
        out["n"]    = len(bucket["abs"])
    if bucket.get("brier"):
        out["brier"] = round(_mean(bucket["brier"]), 4)
        out["hit50"] = round(100 * _mean(bucket["hit50"]), 2) if bucket["hit50"] else None
        out["n"]     = len(bucket["brier"])
    return out


def score_rows(rows, actuals):
    """
    Returns {"by_lead": {lead: {var: metrics}}, "pooled": {var: metrics}}.
    rows: iterable of forecast-like dicts.
    """
    by_lead_var   = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_var_pooled = defaultdict(lambda: defaultdict(list))

    for r in rows:
        tgt = r.get("target_date")
        act = actuals.get(tgt)
        if not act:
            continue
        lead = r.get("lead_days")
        for var in METRIC_FOR:
            fv = r.get(var)
            if fv is None:
                continue
            if var == "precip_prob":
                ap = act.get("precip_amount")
                if ap is None:
                    continue
                obs = 1.0 if ap > 0.01 else 0.0
                br  = ((fv / 100.0) - obs) ** 2
                hit = 1 if ((1 if fv >= 50 else 0) == obs) else 0
                by_lead_var[lead][var]["brier"].append(br)
                by_lead_var[lead][var]["hit50"].append(hit)
                by_var_pooled[var]["brier"].append(br)
                by_var_pooled[var]["hit50"].append(hit)
            else:
                av = act.get(var)
                if av is None:
                    continue
                by_lead_var[lead][var]["abs"].append(abs(fv - av))
                by_lead_var[lead][var]["signed"].append(fv - av)
                by_var_pooled[var]["abs"].append(abs(fv - av))
                by_var_pooled[var]["signed"].append(fv - av)

    return {
        "by_lead": {str(l): {v: _finalize(b) for v, b in vm.items()}
                    for l, vm in sorted(by_lead_var.items())},
        "pooled":  {v: _finalize(b) for v, b in by_var_pooled.items()},
    }


def read_variants_log():
    """variant -> list of forecast rows (same shape as per-source rows)."""
    if not VARIANTS_LOG.exists():
        return {}
    by_variant = defaultdict(list)
    for line in VARIANTS_LOG.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        v = row.get("variant")
        if v:
            by_variant[v].append(row)
    return by_variant


# ───── matched-sample leaderboard ───────────────────────────────────────

def _label_rows_index(rows_by_label):
    """
    Return idx[label][(target_date, lead)] -> forecast value, for each var.
    Produced once per variable.
    """
    pass  # per-var below


def matched_leaderboard(rows_by_label, actuals):
    """
    For each (variable, lead):
      - Find the set of target_dates where (a) actual exists, (b) every
        label in rows_by_label has a value at this (target_date, lead).
      - Compute each label's primary metric (MAE or Brier) over that
        matched sample. Report labels sorted by that metric.
      - Also compute pairwise matched MAE for each label vs. the single
        "pivot" label with the most dates — gives a secondary view when
        no universal overlap exists.

    Returns {var: {lead: {"universal": {...}, "pairwise": {...}}}}.
    """
    # Build fast lookup: label -> var -> (tgt, lead) -> fv
    lookup = defaultdict(lambda: defaultdict(dict))
    for label, rows in rows_by_label.items():
        for r in rows:
            tgt = r.get("target_date")
            lead = r.get("lead_days")
            for var in METRIC_FOR:
                fv = r.get(var)
                if fv is not None:
                    lookup[label][var][(tgt, lead)] = fv

    result = {}
    all_labels = list(rows_by_label.keys())

    for var, primary_metric in METRIC_FOR.items():
        result[var] = {}
        # all (tgt, lead) pairs any label has
        all_keys = set()
        for lab in all_labels:
            all_keys.update(lookup[lab][var].keys())
        # group by lead
        by_lead = defaultdict(list)
        for tgt, lead in all_keys:
            by_lead[lead].append(tgt)

        for lead, _ in sorted(by_lead.items()):
            # Which labels have any coverage at this lead?
            labels_here = [L for L in all_labels
                           if any(l == lead for (_, l) in lookup[L][var].keys())]
            if not labels_here:
                continue
            # UNIVERSAL: target_dates where ALL labels_here have a value at this lead
            per_label_keys = {L: {t for (t, l) in lookup[L][var].keys() if l == lead}
                              for L in labels_here}
            common = set.intersection(*per_label_keys.values()) if per_label_keys else set()
            common = {t for t in common if t in actuals}
            universal_rows = []
            for L in labels_here:
                vals = []
                signed = []
                briers = []
                hits = []
                for t in sorted(common):
                    fv = lookup[L][var].get((t, lead))
                    act = actuals.get(t, {})
                    if fv is None:
                        continue
                    if var == "precip_prob":
                        ap = act.get("precip_amount")
                        if ap is None:
                            continue
                        obs = 1.0 if ap > 0.01 else 0.0
                        briers.append(((fv / 100.0) - obs) ** 2)
                        hits.append(1 if ((1 if fv >= 50 else 0) == obs) else 0)
                    else:
                        av = act.get(var)
                        if av is None:
                            continue
                        vals.append(abs(fv - av))
                        signed.append(fv - av)
                # n_scored reflects observations actually used in this
                # variable's scoring (not the size of the intersection
                # set, which can over-count when a row has a null for
                # the specific variable being scored).
                scored_n = len(vals) if primary_metric == "mae" else len(briers)
                row = {
                    "label":        L,
                    "n_candidates": len(common),
                    "n_scored":     scored_n,
                }
                if primary_metric == "mae" and vals:
                    row["mae"]  = round(_mean(vals), 4)
                    row["bias"] = round(_mean(signed), 4)
                elif primary_metric == "brier" and briers:
                    row["brier"]        = round(_mean(briers), 4)
                    row["hit50"]        = round(100 * _mean(hits), 2)
                    row["experimental"] = True  # def mismatch surfaced below
                universal_rows.append(row)
            universal_rows = [r for r in universal_rows
                              if r.get(primary_metric) is not None]
            universal_rows.sort(key=lambda r: r[primary_metric])

            # PAIRWISE against the label with the most individual coverage at this lead
            coverage = {L: len(per_label_keys[L] & set(actuals.keys()))
                        for L in labels_here}
            pivot = max(coverage, key=coverage.get) if coverage else None
            pairwise = []
            if pivot:
                pivot_keys = per_label_keys[pivot] & set(actuals.keys())
                for L in labels_here:
                    if L == pivot:
                        continue
                    shared = pivot_keys & per_label_keys[L]
                    vals_p, vals_L, briers_p, briers_L = [], [], [], []
                    for t in sorted(shared):
                        act = actuals.get(t, {})
                        fv_p = lookup[pivot][var].get((t, lead))
                        fv_L = lookup[L][var].get((t, lead))
                        if fv_p is None or fv_L is None:
                            continue
                        if var == "precip_prob":
                            ap = act.get("precip_amount")
                            if ap is None:
                                continue
                            obs = 1.0 if ap > 0.01 else 0.0
                            briers_p.append(((fv_p / 100.0) - obs) ** 2)
                            briers_L.append(((fv_L / 100.0) - obs) ** 2)
                        else:
                            av = act.get(var)
                            if av is None:
                                continue
                            vals_p.append(abs(fv_p - av))
                            vals_L.append(abs(fv_L - av))
                    entry = {
                        "vs_pivot":     pivot,
                        "label":        L,
                        "n_candidates": len(shared),
                        "n_scored":     len(vals_p) if primary_metric == "mae" else len(briers_p),
                    }
                    if primary_metric == "mae" and vals_p:
                        entry["mae"]       = round(_mean(vals_L), 4)
                        entry["pivot_mae"] = round(_mean(vals_p), 4)
                        entry["delta"]     = round(entry["mae"] - entry["pivot_mae"], 4)
                    elif primary_metric == "brier" and briers_p:
                        entry["brier"]        = round(_mean(briers_L), 4)
                        entry["pivot_brier"]  = round(_mean(briers_p), 4)
                        entry["delta"]        = round(entry["brier"] - entry["pivot_brier"], 4)
                        entry["experimental"] = True
                    pairwise.append(entry)
                pairwise.sort(key=lambda r: r.get("delta", 1e9))

            result[var][str(lead)] = {
                "universal": universal_rows,
                "pairwise":  pairwise,
            }
    return result


def pooled_leaderboard(scored_by_label):
    """Descriptive pooled ranking. Keep but note the caveat."""
    board = {}
    for var, primary in METRIC_FOR.items():
        rows = []
        for label, scored in scored_by_label.items():
            pv = scored["pooled"].get(var)
            if pv and pv.get(primary) is not None:
                rows.append({"label": label, "metric": primary,
                             "value": pv[primary], "n": pv.get("n", 0)})
        rows.sort(key=lambda r: r["value"])
        board[var] = rows
    return board


def named_pairwise(rows_by_label, actuals, benchmarks):
    """
    For each named benchmark (BAM, NWS, NBM, V0 baseline, …) and each
    (variable, lead): report every other label's matched MAE / Brier
    against the benchmark, over the set of target_dates where BOTH have
    a forecast and an actual exists.

    Returns {benchmark: {variable: {lead: [{label, n_scored, metric, benchmark_metric, delta}]}}}.
    """
    # per-label index: var -> (tgt, lead) -> value
    lookup = defaultdict(lambda: defaultdict(dict))
    for label, rows in rows_by_label.items():
        for r in rows:
            tgt, lead = r.get("target_date"), r.get("lead_days")
            for var in METRIC_FOR:
                fv = r.get(var)
                if fv is not None:
                    lookup[label][var][(tgt, lead)] = fv

    out = {}
    for bench in benchmarks:
        if bench not in rows_by_label:
            out[bench] = {"available": False}
            continue
        out[bench] = {"available": True}
        for var, primary_metric in METRIC_FOR.items():
            per_lead = defaultdict(list)
            for label in rows_by_label:
                if label == bench:
                    continue
                shared_keys = set(lookup[bench][var].keys()) & set(lookup[label][var].keys())
                shared_keys = {(t, l) for (t, l) in shared_keys if t in actuals}
                # group by lead
                by_lead_keys = defaultdict(list)
                for (t, l) in shared_keys:
                    by_lead_keys[l].append(t)
                for lead, dates in by_lead_keys.items():
                    vals_b, vals_L, briers_b, briers_L, hits_b, hits_L = ([] for _ in range(6))
                    for t in sorted(dates):
                        act = actuals.get(t, {})
                        fv_b = lookup[bench][var].get((t, lead))
                        fv_L = lookup[label][var].get((t, lead))
                        if fv_b is None or fv_L is None:
                            continue
                        if var == "precip_prob":
                            ap = act.get("precip_amount")
                            if ap is None:
                                continue
                            obs = 1.0 if ap > 0.01 else 0.0
                            briers_b.append(((fv_b / 100.0) - obs) ** 2)
                            briers_L.append(((fv_L / 100.0) - obs) ** 2)
                        else:
                            av = act.get(var)
                            if av is None:
                                continue
                            vals_b.append(abs(fv_b - av))
                            vals_L.append(abs(fv_L - av))
                    row = {
                        "label":        label,
                        "n_candidates": len(dates),
                        "n_scored":     len(vals_b) if primary_metric == "mae" else len(briers_b),
                    }
                    if primary_metric == "mae" and vals_b:
                        row["mae"]           = round(_mean(vals_L), 4)
                        row["benchmark_mae"] = round(_mean(vals_b), 4)
                        row["delta"]         = round(row["mae"] - row["benchmark_mae"], 4)
                    elif primary_metric == "brier" and briers_b:
                        row["brier"]           = round(_mean(briers_L), 4)
                        row["benchmark_brier"] = round(_mean(briers_b), 4)
                        row["delta"]           = round(row["brier"] - row["benchmark_brier"], 4)
                        row["experimental"]    = True
                    if "delta" in row:
                        per_lead[str(lead)].append(row)
            for lead_key in per_lead:
                per_lead[lead_key].sort(key=lambda r: r["delta"])
            out[bench][var] = dict(per_lead)
    return out


def main():
    forecasts = json.load(open(DATA_DIR / "forecasts.json"))
    actuals   = json.load(open(DATA_DIR / "actuals.json"))

    # HRRR pre-05-20 bug filter
    forecasts = [x for x in forecasts
                 if not (x["source"] == "hrrr" and x["logged_date"] < "2026-05-20")]

    # Per-source
    by_source_rows = defaultdict(list)
    for r in forecasts:
        by_source_rows[r["source"]].append(r)
    source_scores = {s: score_rows(rs, actuals) for s, rs in by_source_rows.items()}

    # Per-variant from the immutable log
    variant_rows = read_variants_log()
    variant_scores = {v: score_rows(rs, actuals) for v, rs in variant_rows.items()}

    # Combined labels
    combined_rows   = {**by_source_rows, **variant_rows}
    combined_scores = {**source_scores, **variant_scores}

    pooled_board    = pooled_leaderboard(combined_scores)
    matched_board   = matched_leaderboard(combined_rows, actuals)
    # Named benchmarks: explicit pairwise vs the comparators the research
    # charter names (BAM, NWS, NBM when ingested, and the V0 operational
    # baseline). Each benchmark is treated as the pivot and every other
    # label's matched MAE/Brier relative to it is reported.
    named_board = named_pairwise(combined_rows, actuals,
                                 benchmarks=["bam", "nws", "nbm", "v0_handtuned_enh"])

    out = {
        "generated_at":          datetime.now(ET).isoformat(),
        "window_actuals":        len(actuals),
        "window_forecasts":      len(forecasts),
        "window_dates":          [min(actuals), max(actuals)] if actuals else [],
        "variant_issuances":     {v: len(rs) for v, rs in variant_rows.items()},
        "by_source":             source_scores,
        "by_variant":            variant_scores,
        "leaderboard_pooled":    pooled_board,
        "leaderboard_matched":   matched_board,
        "named_pairwise":        named_board,
        "caveats": {
            "probability_definition_mismatch": {
                "note": "NWS probabilityOfPrecipitation is per 12-hour period; "
                        "Open-Meteo precipitation_probability_max is MAX hourly "
                        "probability over the day; BAM uses its own definition. "
                        "Brier comparisons across these sources are NOT strictly "
                        "apples-to-apples. A follow-up will normalise to a common "
                        "'probability of measurable precipitation on the calendar "
                        "day' before using any precip-prob leaderboard as a merit "
                        "signal.",
                "affected_sources": ["nws", "om_gfs", "om_ecmwf", "om_icon", "bam"],
            },
            "hrrr_high_bug_suspected": {
                "note": "HRRR pooled high-temperature MAE is anomalously large "
                        "(~5.8°F) versus its low MAE (~3.5°F). fetch_hrrr aggregation "
                        "for daily max is suspected. Pending dedicated fix.",
            },
            "pooled_vs_matched": {
                "note": "Use leaderboard_matched (universal or pairwise) for "
                        "comparing sources or variants. leaderboard_pooled is "
                        "descriptive only — sources cover different date ranges "
                        "(BAM late-2026 onward, HRRR 0-2d leads only, variants "
                        "start Dec 2026), so pooled rankings conflate coverage "
                        "with skill.",
            },
            "variant_history": {
                "note": "V1–V3 variants only started issuing in mid-December 2026. "
                        "Any variant leaderboard entry with N < ~30 is a preview, "
                        "not a verdict.",
            },
        },
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout summary
    print(f"\nAccuracy snapshot — {out['generated_at']}")
    print(f"actuals: {len(actuals)}  forecast rows: {len(forecasts)}")
    print(f"variant issuances: {out['variant_issuances']}")
    for var in ("high", "low", "precip_amount", "precip_prob"):
        board = matched_board.get(var, {})
        if not board:
            continue
        # Pick smallest lead available to show
        lead_key = next(iter(sorted(board.keys(), key=int)), None)
        if not lead_key:
            continue
        print(f"\n{var} @ lead +{lead_key} — matched universal "
              f"(n={board[lead_key]['universal'][0]['n_matched'] if board[lead_key]['universal'] else 0}):")
        for row in board[lead_key]["universal"][:10]:
            m = row.get("mae") if METRIC_FOR[var] == "mae" else row.get("brier")
            print(f"  {row['label']:<22} {METRIC_FOR[var]}={m}")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

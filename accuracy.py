"""
accuracy.py — persisted accuracy metrics for all sources and variants.

Computes:
  - Per-source metrics by lead and variable (MAE, signed-bias, RMSE,
    Brier, Hit@50%, N) from data/forecasts.json ∩ data/actuals.json
  - Per-variant metrics (V1/V2/V3) from data/variants.jsonl once
    there's enough history
  - Leaderboard: pooled MAE/Brier ranking across sources and variants

Writes data/accuracy.json. This is the file Cool Soil IQ and the web
dashboard should read; it is regenerated after every daily fetch.

Nothing in this file is destructive — it only reads forecasts/actuals/
variants.jsonl and writes the summary.
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/Indiana/Indianapolis")

DATA_DIR       = Path("data")
VARIANTS_LOG   = DATA_DIR / "variants.jsonl"
OUT_PATH       = DATA_DIR / "accuracy.json"

# (variable, metric). 'mae-signed' = mean signed error (bias), 'brier'
# includes hit-rate as a companion metric.
METRICS = {
    "high":          ["mae", "rmse", "bias", "n"],
    "low":           ["mae", "rmse", "bias", "n"],
    "precip_amount": ["mae", "rmse", "bias", "n"],
    "precip_prob":   ["brier", "hit50", "n"],
    "cloud_cover":   ["mae", "rmse", "bias", "n"],
}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _rmse(xs):
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else None


def _finalize(bucket):
    out = {}
    if "abs" in bucket and bucket["abs"]:
        out["mae"]  = round(_mean(bucket["abs"]), 4)
        out["rmse"] = round(_rmse(bucket["signed"]), 4)   # rmse uses signed → magnitude = abs
        out["bias"] = round(_mean(bucket["signed"]), 4)
        out["n"]    = len(bucket["abs"])
    if "brier" in bucket and bucket["brier"]:
        out["brier"] = round(_mean(bucket["brier"]), 4)
        out["hit50"] = round(100 * _mean(bucket["hit50"]), 2) if bucket["hit50"] else None
        out["n"]     = len(bucket["brier"])
    return out


def score_source_or_variant(label_key, rows, actuals):
    """
    rows: iterable of forecast-like dicts with logged_date / target_date /
          lead_days / variable fields. label_key identifies which group
          (e.g. a source, a variant); used only for buckets.

    Returns {lead: {variable: metrics}} + {"pooled": {variable: metrics}}
    """
    by_lead_var   = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_var_pooled = defaultdict(lambda: defaultdict(list))

    for r in rows:
        tgt = r.get("target_date")
        act = actuals.get(tgt)
        if not act:
            continue
        lead = r.get("lead_days")
        for var in METRICS:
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

    out = {"by_lead": {}, "pooled": {}}
    for lead, varmap in sorted(by_lead_var.items()):
        out["by_lead"][str(lead)] = {var: _finalize(b) for var, b in varmap.items()}
    out["pooled"] = {var: _finalize(b) for var, b in by_var_pooled.items()}
    return out


def read_variants():
    """Read the append-only variants log. Returns dict variant → [rows]."""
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


def leaderboard(by_label):
    """
    Produce a simple pooled leaderboard: for each variable, sort labels
    (sources or variants) by the primary metric.
    """
    rank_metric = {
        "high":          "mae",
        "low":           "mae",
        "precip_amount": "mae",
        "precip_prob":   "brier",
        "cloud_cover":   "mae",
    }
    board = {}
    for var, metric in rank_metric.items():
        rows = []
        for label, scores in by_label.items():
            pv = scores["pooled"].get(var)
            if pv and pv.get(metric) is not None:
                rows.append({
                    "label":  label,
                    "metric": metric,
                    "value":  pv[metric],
                    "n":      pv.get("n", 0),
                })
        rows.sort(key=lambda r: r["value"])
        board[var] = rows
    return board


def main():
    forecasts = json.load(open(DATA_DIR / "forecasts.json"))
    actuals   = json.load(open(DATA_DIR / "actuals.json"))

    # Filter HRRR pre-fix
    forecasts = [x for x in forecasts
                 if not (x["source"] == "hrrr" and x["logged_date"] < "2026-05-20")]

    # Per-source scores
    by_source = defaultdict(list)
    for r in forecasts:
        by_source[r["source"]].append(r)
    source_scores = {s: score_source_or_variant(s, rows, actuals)
                     for s, rows in by_source.items()}

    # Per-variant scores (from variants.jsonl, immutable issuance log)
    variants = read_variants()
    variant_scores = {v: score_source_or_variant(v, rows, actuals)
                      for v, rows in variants.items()}

    # Combined leaderboard: sources + variants, pooled only
    combined = {**source_scores, **variant_scores}
    board = leaderboard(combined)

    out = {
        "generated_at":       datetime.now(ET).isoformat(),
        "window_actuals":     len(actuals),
        "window_forecasts":   len(forecasts),
        "window_dates":       [min(actuals), max(actuals)] if actuals else [],
        "variant_issuances":  {v: len(rs) for v, rs in variants.items()},
        "by_source":          source_scores,
        "by_variant":         variant_scores,
        "leaderboard_pooled": board,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout summary
    print(f"\nAccuracy snapshot — {out['generated_at']}")
    print(f"actuals: {len(actuals)}   forecast rows: {len(forecasts)}")
    print(f"variant issuances so far: {out['variant_issuances']}")
    for var in ("high", "low", "precip_amount", "precip_prob"):
        print(f"\nLeaderboard — {var}:")
        for row in board.get(var, [])[:8]:
            print(f"  {row['label']:<12} {row['metric']} = {row['value']:.3f}  (n={row['n']})")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()

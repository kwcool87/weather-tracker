"""
forecast_engine.py — produce V1/V2/V3 forecast variants with full provenance.

Reads the most recent logged_date from data/forecasts.json, fits per-source
historical skill and bias from data/forecasts.json + data/actuals.json, and
writes three independent variant forecasts:

  V1 — equal-weight model average
  V2 — historical skill-weighted average (weight ∝ 1 / MAE or 1 / Brier)
  V3 — skill-weighted average with per-source systematic bias correction
       on temperature; precipitation-amount bias correction applied via
       the same mean-signed-error subtraction; precipitation probability
       and cloud cover inherit V2 (probability calibration deferred to V5)

Each issued forecast is appended to data/variants.jsonl with provenance
(per-source raw value, weight, bias) so later analysis can reconstruct
exactly which inputs produced which blend. Latest variants also written
to data/variants/latest_v{1,2,3}.json for convenience.

Nothing in this file mutates history: data/variants.jsonl is append-only.
"""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/Indiana/Indianapolis")

DATA_DIR = Path("data")
VARIANTS_DIR = DATA_DIR / "variants"
VARIANTS_LOG = DATA_DIR / "variants.jsonl"

# Variables we produce per day. Each has a "kind" that governs the metric
# used to compute skill weights (lower = better) and whether to apply
# systematic-bias correction.
VARIABLES = [
    # (name, kind, bias-correct-in-V3?)
    ("high",          "mae",   True),
    ("low",           "mae",   True),
    ("precip_amount", "mae",   True),
    ("precip_prob",   "brier", False),   # calibration deferred to V5
    ("cloud_cover",   "mae",   False),   # no observed vs forecast in actuals; skip bias
]

# Sources that actually contribute to blends. Order controls tie-breaking.
SOURCES = ["nws", "om_gfs", "om_ecmwf", "om_icon", "hrrr", "bam"]


# ───── historical skill + bias ──────────────────────────────────────────

def compute_skill(forecasts, actuals):
    """
    For each (source, lead_days, variable) return:
      {"mae": float | None, "brier": float | None, "bias": float | None, "n": int}

    Skill is computed over all history available in forecasts.json joined
    against actuals.json. HRRR rows logged before 2026-05-20 (pre-APCP-fix)
    are excluded so their bugged precip values don't poison the weights.
    """
    buckets = defaultdict(lambda: {"abs": [], "signed": [], "brier": []})
    for row in forecasts:
        if row["source"] == "hrrr" and row["logged_date"] < "2026-05-20":
            continue
        act = actuals.get(row["target_date"])
        if not act:
            continue
        key_prefix = (row["source"], row["lead_days"])
        for var, kind, _ in VARIABLES:
            fv = row.get(var)
            if fv is None:
                continue
            if kind == "mae":
                # Observed value must exist in actuals
                av = act.get(var)
                if av is None:
                    continue
                buckets[(key_prefix, var)]["abs"].append(abs(fv - av))
                buckets[(key_prefix, var)]["signed"].append(fv - av)
            elif kind == "brier":
                # Precipitation probability: calibrate against occurrence of
                # measurable precipitation (> 0.01 in).
                ap = act.get("precip_amount")
                if ap is None:
                    continue
                obs = 1.0 if ap > 0.01 else 0.0
                buckets[(key_prefix, var)]["brier"].append(((fv / 100.0) - obs) ** 2)

    out = {}
    for (prefix, var), b in buckets.items():
        src, lead = prefix
        mae    = sum(b["abs"])    / len(b["abs"])    if b["abs"]    else None
        brier  = sum(b["brier"])  / len(b["brier"])  if b["brier"]  else None
        bias   = sum(b["signed"]) / len(b["signed"]) if b["signed"] else None
        n      = max(len(b["abs"]), len(b["brier"]))
        out[(src, lead, var)] = {"mae": mae, "brier": brier, "bias": bias, "n": n}
    return out


# ───── blend math ───────────────────────────────────────────────────────

def _skill_weight(skill_record, kind):
    """Convert a per-source skill record into an unnormalised weight."""
    if kind == "mae":
        mae = skill_record.get("mae")
        if mae is None or mae < 0:
            return None
        return 1.0 / (mae + 0.5)    # floor so one near-zero source doesn't dominate
    if kind == "brier":
        br = skill_record.get("brier")
        if br is None or br < 0:
            return None
        return 1.0 / (br + 0.05)
    return None


def blend(variant, lead, variable, kind, source_values, skill_table, bias_correct):
    """
    Return (value, provenance) where provenance is a per-source dict:
      {src: {"value": ..., "weight": ..., "bias": ...}}

    variant: "v1" | "v2" | "v3"
    source_values: {src: raw_value}
    """
    if not source_values:
        return None, {}

    provenance = {}
    weighted_sum = 0.0
    total_w = 0.0

    for src, raw in source_values.items():
        if raw is None:
            continue
        rec = skill_table.get((src, lead, variable))
        bias = (rec or {}).get("bias")
        # Only use bias correction in V3 and only when we have one, and only for
        # variables flagged for bias correction.
        adjusted = raw
        bias_used = None
        if variant == "v3" and bias_correct and bias is not None:
            adjusted = raw - bias
            bias_used = bias

        if variant == "v1":
            w = 1.0
        else:
            w = _skill_weight(rec or {}, kind)
            if w is None:
                # Fall back to equal weight if skill is unknown for this
                # source/lead/variable — better to include than exclude.
                w = 0.5

        provenance[src] = {"value": raw, "weight": w, "bias": bias_used}
        weighted_sum += w * adjusted
        total_w += w

    if total_w == 0:
        return None, provenance

    value = weighted_sum / total_w
    # Normalise weights in provenance for readability
    for src in provenance:
        provenance[src]["weight"] = round(provenance[src]["weight"] / total_w, 4)

    # Variable-appropriate rounding
    if variable in ("high", "low", "cloud_cover", "precip_prob"):
        value = round(value)
        if variable == "precip_prob":
            value = max(0, min(100, value))
    else:
        value = round(value, 2)
        if variable == "precip_amount":
            value = max(0.0, value)
    return value, provenance


# ───── main ─────────────────────────────────────────────────────────────

def main():
    forecasts = json.load(open(DATA_DIR / "forecasts.json"))
    actuals   = json.load(open(DATA_DIR / "actuals.json"))

    skill_table = compute_skill(forecasts, actuals)

    # Current day's raw forecasts, grouped by lead
    latest_logged = max(x["logged_date"] for x in forecasts)
    today_rows = [x for x in forecasts if x["logged_date"] == latest_logged]
    by_lead = defaultdict(dict)   # lead -> {source: row}
    for r in today_rows:
        by_lead[r["lead_days"]][r["source"]] = r

    now_iso = datetime.now(ET).isoformat()

    outputs = {"v1": [], "v2": [], "v3": []}

    for lead in sorted(by_lead):
        rows = by_lead[lead]
        target_date = next(iter(rows.values()))["target_date"]
        for variant in ("v1", "v2", "v3"):
            day = {
                "variant":     variant,
                "issued_at":   now_iso,
                "logged_date": latest_logged,
                "target_date": target_date,
                "lead_days":   lead,
                "inputs":      {},
            }
            for var, kind, bc in VARIABLES:
                src_vals = {s: rows[s].get(var) for s in rows if rows[s].get(var) is not None}
                val, prov = blend(variant, lead, var, kind, src_vals, skill_table, bc)
                day[var] = val
                day["inputs"][var] = prov
            outputs[variant].append(day)

    # Write latest per variant (overwrites)
    VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
    for v, days in outputs.items():
        latest = {"logged_date": latest_logged, "issued_at": now_iso, "days": days}
        (VARIANTS_DIR / f"latest_{v}.json").write_text(json.dumps(latest, indent=2))

    # Append each variant's full issuance into the immutable log
    with open(VARIANTS_LOG, "a") as fp:
        for v in ("v1", "v2", "v3"):
            for day in outputs[v]:
                fp.write(json.dumps(day) + "\n")

    # Short stdout summary
    print(f"\nForecast engine — issued {now_iso}")
    print(f"logged_date: {latest_logged}   leads: {len(by_lead)}   "
          f"skill-table size: {len(skill_table)} entries")
    print(f"\n{'variant':<4} {'+':>3} {'high':>5} {'low':>5} {'precip':>7} {'prob':>5}")
    print("-" * 36)
    for i, lead in enumerate(sorted(by_lead)):
        for v in ("v1", "v2", "v3"):
            d = outputs[v][i]
            hi = f"{d['high']}°" if d['high'] is not None else "—"
            lo = f"{d['low']}°"  if d['low']  is not None else "—"
            pa = f'{d["precip_amount"]:.2f}"' if d["precip_amount"] is not None else "—"
            pp = f'{d["precip_prob"]}%' if d["precip_prob"] is not None else "—"
            print(f"{v:<4} {lead:>3} {hi:>5} {lo:>5} {pa:>7} {pp:>5}")
    print(f"\nWrote data/variants/latest_v[1-3].json and appended to data/variants.jsonl")


if __name__ == "__main__":
    main()

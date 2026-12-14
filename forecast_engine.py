"""
forecast_engine.py — produce V0–V3 forecast variants with full provenance.

Source-group discipline (from the research charter):

  INDEPENDENT = ["om_gfs", "om_ecmwf", "om_icon", "hrrr"]
      Numerical model guidance only. NWS, NBM, and BAM are excluded.
      Variants ending in "_ind" are built from this group.

  ENHANCED    = INDEPENDENT + ["nws"]   (NBM will be added when fetched)
      Numerical guidance plus NWS office forecast. Variants ending in
      "_enh" are built from this group.

  BENCHMARKS  = all sources, including BAM, NWS, and individual numerical
      models. These are scored but NEVER enter a blend.

BAM is never an input to a variant. It stays in actuals-scoring only.

Variants produced each run:

  v0_handtuned_enh   reads data/custom_forecast.json produced earlier in
                     the pipeline — the hand-tuned best-of-breed blend
                     preserved as the operational baseline.
  v1_equal_ind       equal-weight mean, independent group
  v1_equal_enh       equal-weight mean, enhanced group
  v2_skill_ind       skill-weighted mean, independent group
  v2_skill_enh       skill-weighted mean, enhanced group
  v3_biasskill_ind   v2 + systematic-bias correction on temp + precip amt
  v3_biasskill_enh   v3 on enhanced group

Weighting (v2, v3):

    w_i = 1 / (metric_i + reg)          when N_i >= MIN_N
    w_i = climatological prior          when N_i < MIN_N

  climatological prior = median w over all sources that DO meet N >= MIN_N
  at the same (lead, variable). This prevents an untested source from
  getting more weight than a historically accurate source.

  Shrinkage: w_i *= N_i / (N_i + SHRINK_K) so a source with 3 lucky rows
  cannot outweigh one with 200 reasonable rows.

Bias correction (v3):

    Applied only when N_i >= MIN_N AND |bias_i| exceeds its standard
    error (otherwise the bias is within noise and correcting adds error).

Archival (data/variants.jsonl):

  Append-only, idempotent. Before appending, each (variant, logged_date,
  lead_days) is checked for an existing entry — first write wins. Each
  entry carries issuance_id (uuid4), training_window_end (last actual
  used), training_sample_counts per source, and the exact per-source
  value/weight/bias.

Probability-definition caveat: NWS periods are 12-hour day/night;
Open-Meteo precipitation_probability_max is MAX hourly probability over
the day; BAM uses its own definition. These are not strictly comparable
as single-day-occurrence Brier inputs. Documented in docs/FORECAST_ENGINE.md.
"""

import json
import math
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/Indiana/Indianapolis")

# Engine identifier recorded in every issuance row. Bump when the
# blending algorithm changes in a way that should break comparability
# of future issuances with past ones.
ENGINE_VERSION = "forecast_engine/1.3.0"

DATA_DIR      = Path("data")
VARIANTS_DIR  = DATA_DIR / "variants"
VARIANTS_LOG  = DATA_DIR / "variants.jsonl"
CUSTOM_FCST   = DATA_DIR / "custom_forecast.json"

INDEPENDENT = ["om_gfs", "om_ecmwf", "om_icon", "hrrr"]
ENHANCED    = INDEPENDENT + ["nws"]     # NBM added when ingested
BENCHMARKS  = ENHANCED + ["bam"]        # scoring only; never a blend input

# BAM must never contribute to any blend. Guard constant for tests.
BLEND_BLOCKED = {"bam"}

# Per-source field quarantine. Entries here are excluded from both the
# skill table (so nothing is trained on bad data) and the blend inputs
# (so nothing uses them even if the skill table did list them). This is
# the mechanism for isolating known upstream bugs until their fetcher
# fix lands. Documented in docs/FORECAST_ENGINE.md §8.11.
FIELD_QUARANTINE = {
    ("hrrr", "high"): "HRRR daily-max aggregation suspected wrong; see caveats",
}

# Weighting controls
MIN_N      = 20      # need at least this many obs before a source's own skill is trusted
SHRINK_K   = 20      # Bayesian-style shrinkage strength on effective weight
REG_MAE    = 0.5     # temperature / amount regularisation to avoid 1/0
REG_BRIER  = 0.05    # probability regularisation

VARIABLES = [
    # (name, kind, bias-correct-in-V3?)
    ("high",          "mae",   True),
    ("low",           "mae",   True),
    ("precip_amount", "mae",   True),
    ("precip_prob",   "brier", False),   # calibration deferred to EMOS
    ("cloud_cover",   "mae",   False),   # no observed vs forecast bias correction warranted
]

# Variant catalogue. Each entry: (name, method, source_group_name).
# The naming convention is:
#   v{tier}{method_suffix}_{group_suffix}
# Tier numbering is historical — the ordering shouldn't be read as
# "v3 beats v2 beats v1" in general; it's a tag to reference the
# commit that introduced each, not a claim.
VARIANTS = [
    ("v0_handtuned_enh",     "handtuned",         "enhanced"),
    # V1: equal-weight baseline
    ("v1_equal_ind",         "equal",             "independent"),
    ("v1_equal_enh",         "equal",             "enhanced"),
    # V1b: equal weight + mean bias correction. Isolates the
    # "bias correction value" from the "skill weighting value" — if V1b
    # performs close to V3, bias correction is the dominant factor and
    # skill weighting adds little on top.
    ("v1b_equalbias_ind",    "equal_bias",        "independent"),
    ("v1b_equalbias_enh",    "equal_bias",        "enhanced"),
    # V2: historical skill-weighted average
    ("v2_skill_ind",         "skill",             "independent"),
    ("v2_skill_enh",         "skill",             "enhanced"),
    # V3: skill weighting + mean bias correction
    ("v3_biasskill_ind",     "skill_bias",        "independent"),
    ("v3_biasskill_enh",     "skill_bias",        "enhanced"),
    # V3m: skill weighting + median bias correction (robust to outlier
    # busts). Tests whether median or mean bias is the better summary
    # for our error distribution.
    ("v3m_medianbias_ind",   "skill_median_bias", "independent"),
    ("v3m_medianbias_enh",   "skill_median_bias", "enhanced"),
    # V4: skill weighting + CONDITIONAL bias correction. Per-source
    # ridge regression of signed error on (cloud, season sin/cos) using
    # training data only. Tests the hypothesis that model errors depend
    # on identifiable atmospheric conditions and the dependence can be
    # exploited out-of-sample.
    ("v4_condbias_ind",      "skill_condbias",    "independent"),
    ("v4_condbias_enh",      "skill_condbias",    "enhanced"),
]

GROUPS = {"independent": INDEPENDENT, "enhanced": ENHANCED}


# ───── historical skill + bias ──────────────────────────────────────────

def compute_skill(forecasts, actuals, training_cutoff, training_window_days=None):
    """
    For each (source, lead_days, variable) return:
      {"mae": float|None, "brier": float|None, "bias": float|None,
       "bias_se": float|None, "n": int}

    training_cutoff: ISO date (REQUIRED). Observations with
      target_date > training_cutoff are excluded. Pass the last observed
      date in live mode; pass the backtest "as-of" date for replays.

    training_window_days: if set to int N, also exclude observations with
      target_date < (training_cutoff - N days) — i.e. use only the last
      N days of history. Default None = expanding window (everything up
      to the cutoff).
    """
    if not training_cutoff:
        raise ValueError(
            "training_cutoff is required — pass the latest usable observation "
            "date to prevent future-leak in backtest runs"
        )
    # Deferred import so unit tests that mock skill tables don't drag numpy.
    from conditional_bias import (
        compute_predictors, fit_ridge, MIN_COND_N, FEATURE_NAMES,
    )

    # Rolling-window cutoff — None means no lower bound.
    window_start = None
    if training_window_days is not None:
        from datetime import date as _date, timedelta
        try:
            window_start = (_date.fromisoformat(training_cutoff)
                            - timedelta(days=int(training_window_days))).isoformat()
        except (ValueError, TypeError):
            window_start = None

    buckets = defaultdict(lambda: {"abs": [], "signed": [], "brier": [],
                                    "cond_X": [], "cond_y": []})
    for row in forecasts:
        if row["source"] == "hrrr" and row["logged_date"] < "2026-05-20":
            continue  # pre-APCP-fix bug
        tgt = row["target_date"]
        if tgt > training_cutoff:
            continue
        if window_start is not None and tgt < window_start:
            continue
        act = actuals.get(tgt)
        if not act:
            continue
        key = (row["source"], row["lead_days"])
        for var, kind, _ in VARIABLES:
            # Field-level quarantine: known-bad source-variable pairs never
            # enter the skill table.
            if (row["source"], var) in FIELD_QUARANTINE:
                continue
            fv = row.get(var)
            if fv is None:
                continue
            if kind == "mae":
                av = act.get(var)
                if av is None:
                    continue
                buckets[(key, var)]["abs"].append(abs(fv - av))
                buckets[(key, var)]["signed"].append(fv - av)
                # Record (predictors, signed_error) for the conditional-
                # bias ridge fit. Only MAE variables get this treatment —
                # probability calibration is a separate problem.
                xs = compute_predictors(row)
                if xs is not None:
                    buckets[(key, var)]["cond_X"].append(xs)
                    buckets[(key, var)]["cond_y"].append(fv - av)
            elif kind == "brier":
                ap = act.get("precip_amount")
                if ap is None:
                    continue
                obs = 1.0 if ap > 0.01 else 0.0
                buckets[(key, var)]["brier"].append(((fv / 100.0) - obs) ** 2)

    out = {}
    for (prefix, var), b in buckets.items():
        src, lead = prefix
        mae = sum(b["abs"]) / len(b["abs"]) if b["abs"] else None
        brier = sum(b["brier"]) / len(b["brier"]) if b["brier"] else None
        bias = sum(b["signed"]) / len(b["signed"]) if b["signed"] else None
        # Median bias — robust to outlier days (big busts) that dominate
        # the mean. When precip errors or occasional 15°F misses skew
        # the mean bias, median is a less-noisy summary.
        bias_median = None
        if b["signed"]:
            srt = sorted(b["signed"])
            n_ = len(srt)
            mid = n_ // 2
            bias_median = srt[mid] if n_ % 2 else 0.5 * (srt[mid - 1] + srt[mid])
        # SE of mean signed error
        bias_se = None
        if b["signed"] and len(b["signed"]) >= 2:
            mu = bias
            var_s = sum((x - mu) ** 2 for x in b["signed"]) / (len(b["signed"]) - 1)
            bias_se = math.sqrt(var_s / len(b["signed"]))
        n = max(len(b["abs"]), len(b["brier"]))
        # Conditional-bias ridge fit — only for MAE variables, and only
        # when we have at least MIN_COND_N (= 60) training rows. Below
        # that, fall back to the unconditional mean/median bias.
        cond_bias_beta = None
        if len(b["cond_X"]) >= MIN_COND_N:
            cond_bias_beta = fit_ridge(b["cond_X"], b["cond_y"])
        out[(src, lead, var)] = {
            "mae": mae, "brier": brier,
            "bias": bias, "bias_median": bias_median, "bias_se": bias_se,
            "cond_bias_beta":    cond_bias_beta,
            "cond_feature_names": list(FEATURE_NAMES) if cond_bias_beta else None,
            "cond_n":             len(b["cond_X"]),
            "n": n,
        }
    return out


# ───── weight computation ───────────────────────────────────────────────

def _raw_weight(rec, kind):
    """Inverse-error weight for a single source. None if not computable."""
    if kind == "mae":
        mae = rec.get("mae")
        if mae is None or mae < 0:
            return None
        return 1.0 / (mae + REG_MAE)
    if kind == "brier":
        br = rec.get("brier")
        if br is None or br < 0:
            return None
        return 1.0 / (br + REG_BRIER)
    return None


def climatological_prior(skill_table, group_sources, lead, variable, kind):
    """
    Median raw weight across all group_sources that have N >= MIN_N at
    this (lead, variable). None if no source meets the bar.
    """
    ws = []
    for s in group_sources:
        rec = skill_table.get((s, lead, variable))
        if not rec or rec["n"] < MIN_N:
            continue
        w = _raw_weight(rec, kind)
        if w is not None:
            ws.append(w)
    if not ws:
        return None
    ws.sort()
    mid = len(ws) // 2
    if len(ws) % 2:
        return ws[mid]
    return 0.5 * (ws[mid - 1] + ws[mid])


def source_weight(skill_table, group_sources, src, lead, variable, kind):
    """
    Final weight for source src at (lead, variable), applying:
      - climatological prior fallback when N < MIN_N
      - sample-size shrinkage N / (N + SHRINK_K)

    Returns (weight, used_prior_bool, n).
    """
    rec = skill_table.get((src, lead, variable), {"n": 0})
    n = rec.get("n", 0)
    if n >= MIN_N:
        raw = _raw_weight(rec, kind)
        if raw is None:
            # has N but kind is wrong (e.g. HRRR has no brier)
            return (0.0, False, n)
        shrunk = raw * (n / (n + SHRINK_K))
        return (shrunk, False, n)
    # Not enough samples: use prior, shrunk as if we had a tiny prior sample
    prior = climatological_prior(skill_table, group_sources, lead, variable, kind)
    if prior is None:
        return (0.0, True, n)
    # Prior gets scaled DOWN: we don't trust it as hard as a well-observed source
    return (prior * (max(n, 1) / (max(n, 1) + SHRINK_K * 2)), True, n)


def should_correct_bias(rec):
    """Only correct bias when it's statistically distinguishable from zero."""
    if not rec:
        return False
    bias, se, n = rec.get("bias"), rec.get("bias_se"), rec.get("n", 0)
    if bias is None or n < MIN_N:
        return False
    if se is None or se <= 0:
        return False
    return abs(bias) > se


# ───── blend math ───────────────────────────────────────────────────────

def blend_sources(method, lead, variable, kind, bias_correct,
                  source_values, skill_table, group_sources,
                  source_rows=None):
    """
    source_values: {src: raw_value} — MUST be pre-filtered to group_sources.
    source_rows:   {src: full_row}  — optional; required for method
                   "skill_condbias" which needs the forecast's own
                   predictor features (cloud cover, target date).
    Returns (value, {src: {"value", "weight", "bias"}}).
    """
    if not source_values:
        return None, {}

    provenance = {}
    weighted_sum = 0.0
    total_w = 0.0

    # Lazy import so unit tests of blend math stay numpy-free.
    if method == "skill_condbias":
        from conditional_bias import apply_conditional_bias

    for src, raw in source_values.items():
        if src in BLEND_BLOCKED:
            # Hard guard — belt-and-braces with source-group filter above.
            continue
        if (src, variable) in FIELD_QUARANTINE:
            # Quarantined source/variable — exclude from blend entirely.
            continue
        if raw is None:
            continue
        rec = skill_table.get((src, lead, variable))
        adjusted = raw
        bias_used = None
        # Which methods apply bias correction:
        #   skill_bias         — V3: subtract mean signed error (gated on significance)
        #   skill_median_bias  — V3m: subtract median signed error (gated on N)
        #   skill_condbias     — V4: subtract conditional (ridge-predicted) bias
        #   equal_bias         — V1b: equal weight + mean bias correction
        apply_bias = bias_correct and method in (
            "skill_bias", "skill_median_bias", "skill_condbias", "equal_bias",
        )
        if apply_bias and rec is not None:
            if method == "skill_median_bias":
                if rec.get("n", 0) >= MIN_N and rec.get("bias_median") is not None:
                    bias_used = rec["bias_median"]
                    adjusted = raw - bias_used
            elif method == "skill_condbias":
                # Need the source's forecast row to compute predictors.
                # If source_rows wasn't passed (unit-test shortcut) or
                # the ridge wasn't fit (insufficient history), fall back
                # to the same gated mean bias V3 uses.
                beta = rec.get("cond_bias_beta")
                fr = (source_rows or {}).get(src)
                if beta is not None and fr is not None:
                    bias_used = apply_conditional_bias(beta, fr)
                if bias_used is None and should_correct_bias(rec):
                    bias_used = rec["bias"]
                if bias_used is not None:
                    adjusted = raw - bias_used
            else:
                # Mean bias — gated on significance (|bias| > bias_se)
                if should_correct_bias(rec):
                    bias_used = rec["bias"]
                    adjusted = raw - bias_used

        # Weighting:
        #   equal, equal_bias           → weight = 1 (equal)
        #   skill, skill_bias, skill_median_bias, skill_condbias → inverse-error weights
        if method in ("equal", "equal_bias"):
            w = 1.0
        else:
            w, _, _ = source_weight(skill_table, group_sources, src, lead, variable, kind)
            if w <= 0:
                continue  # excluded this source for this variable (no usable skill)

        provenance[src] = {"value": raw, "weight": w, "bias": bias_used}
        weighted_sum += w * adjusted
        total_w += w

    if total_w == 0:
        return None, provenance

    value = weighted_sum / total_w
    for src in provenance:
        provenance[src]["weight"] = round(provenance[src]["weight"] / total_w, 4)

    if variable in ("high", "low", "cloud_cover", "precip_prob"):
        value = round(value)
        if variable == "precip_prob":
            value = max(0, min(100, value))
    else:
        value = round(value, 2)
        if variable == "precip_amount":
            value = max(0.0, value)
    return value, provenance


# ───── v0 passthrough ───────────────────────────────────────────────────

def load_v0_from_custom_forecast():
    """Return day-dicts shaped like the blend output, read from custom_forecast.json."""
    if not CUSTOM_FCST.exists():
        return None
    data = json.loads(CUSTOM_FCST.read_text())
    out = []
    for d in data.get("days", []):
        out.append({
            "lead_days":     d["lead_days"],
            "target_date":   d["target_date"],
            "high":          d.get("high"),
            "low":           d.get("low"),
            "precip_amount": d.get("precip_amount"),
            "precip_prob":   d.get("precip_prob"),
            "cloud_cover":   d.get("cloud_cover"),
            # V0 provenance: which source was chosen per variable, by the
            # hand-tuned best-of-breed picker.
            "inputs":        {var: {"chosen_source": d.get("sources", {}).get(var)}
                              for var in ("high", "low", "precip_amount", "precip_prob", "cloud_cover")},
        })
    return out


# ───── idempotent append ────────────────────────────────────────────────

def existing_keys():
    """Return set of (variant, logged_date, lead_days) already recorded."""
    if not VARIANTS_LOG.exists():
        return set()
    seen = set()
    for line in VARIANTS_LOG.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        seen.add((row.get("variant"), row.get("logged_date"), row.get("lead_days")))
    return seen


# ───── main ─────────────────────────────────────────────────────────────

def _max_available_actual(actuals):
    return max(actuals.keys()) if actuals else None


def main():
    forecasts = json.load(open(DATA_DIR / "forecasts.json"))
    actuals   = json.load(open(DATA_DIR / "actuals.json"))

    training_window_end = _max_available_actual(actuals)
    if not training_window_end:
        raise RuntimeError(
            "No actuals in data/actuals.json — cannot establish a training "
            "cutoff. Refusing to issue variants from an empty skill table."
        )
    skill_table = compute_skill(forecasts, actuals, training_cutoff=training_window_end)

    # Current day's raw forecasts, grouped by lead. Filter to benchmarked
    # sources but blending will further filter to each variant's group.
    latest_logged = max(x["logged_date"] for x in forecasts)
    today_rows = [x for x in forecasts if x["logged_date"] == latest_logged
                                      and x["source"] in BENCHMARKS]
    by_lead = defaultdict(dict)
    for r in today_rows:
        by_lead[r["lead_days"]][r["source"]] = r

    now_iso = datetime.now(ET).isoformat()

    v0_days = load_v0_from_custom_forecast() or []
    v0_by_lead = {d["lead_days"]: d for d in v0_days}

    already = existing_keys()
    outputs = defaultdict(list)   # variant_name -> list of day dicts

    for lead in sorted(by_lead):
        rows = by_lead[lead]
        target_date = next(iter(rows.values()))["target_date"]

        for variant_name, method, group_name in VARIANTS:
            key = (variant_name, latest_logged, lead)
            if key in already:
                continue   # idempotent: already issued today

            if method == "handtuned":
                v0 = v0_by_lead.get(lead)
                if not v0:
                    continue
                day = {
                    "variant":              variant_name,
                    "method":               method,
                    "source_group":         group_name,
                    "engine_version":       ENGINE_VERSION,
                    "algorithm_version":    "handtuned/1.0",
                    "issuance_id":          str(uuid.uuid4()),
                    "issued_at":            now_iso,
                    "training_window_end":  training_window_end,
                    "logged_date":          latest_logged,
                    "target_date":          v0["target_date"],
                    "lead_days":            v0["lead_days"],
                    "high":                 v0.get("high"),
                    "low":                  v0.get("low"),
                    "precip_amount":        v0.get("precip_amount"),
                    "precip_prob":          v0.get("precip_prob"),
                    "precip_prob_experimental": True,
                    "cloud_cover":          v0.get("cloud_cover"),
                    "inputs":               v0.get("inputs", {}),
                }
                outputs[variant_name].append(day)
                continue

            group_sources = GROUPS[group_name]
            group_rows = {s: rows[s] for s in group_sources if s in rows}

            # Algorithm version is per-method so a code change to one
            # method does not silently invalidate comparisons for others.
            algo_version = {
                "equal":              "equal/1.0",
                "equal_bias":         "equal-biascorr/1.0",
                "skill":              "skill-shrunk-prior/1.0",
                "skill_bias":         "skill-shrunk-prior-biascorr/1.0",
                "skill_median_bias":  "skill-shrunk-prior-medianbias/1.0",
                "skill_condbias":     "skill-shrunk-prior-condbias-ridge/1.0",
            }.get(method, "unknown/0.0")

            day = {
                "variant":              variant_name,
                "method":               method,
                "source_group":         group_name,
                "engine_version":       ENGINE_VERSION,
                "algorithm_version":    algo_version,
                "issuance_id":          str(uuid.uuid4()),
                "issued_at":            now_iso,
                "training_window_end":  training_window_end,
                "logged_date":          latest_logged,
                "target_date":          target_date,
                "lead_days":            lead,
                "inputs":               {},
                "training_sample_counts": {},
                "precip_prob_experimental": True,
            }
            for var, kind, bc in VARIABLES:
                src_vals = {s: group_rows[s].get(var)
                            for s in group_rows if group_rows[s].get(var) is not None}
                val, prov = blend_sources(
                    method, lead, var, kind, bc, src_vals, skill_table, group_sources,
                    source_rows=group_rows,
                )
                day[var] = val
                day["inputs"][var] = prov
                # record N per source for this (lead, variable)
                day["training_sample_counts"][var] = {
                    s: skill_table.get((s, lead, var), {}).get("n", 0)
                    for s in group_rows
                }
            outputs[variant_name].append(day)

    # Write latest snapshot per variant
    VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
    for variant_name, days in outputs.items():
        if not days:
            continue
        latest = {"logged_date": latest_logged, "issued_at": now_iso, "days": days}
        (VARIANTS_DIR / f"latest_{variant_name}.json").write_text(json.dumps(latest, indent=2))

    # Append to the immutable log
    appended = 0
    if any(outputs.values()):
        with open(VARIANTS_LOG, "a") as fp:
            for variant_name, _, _ in VARIANTS:
                for day in outputs.get(variant_name, []):
                    fp.write(json.dumps(day) + "\n")
                    appended += 1

    # Short stdout summary
    print(f"\nForecast engine — issued {now_iso}")
    print(f"logged_date: {latest_logged}   training_window_end: {training_window_end}")
    print(f"variants appended: {appended}   (skipped duplicates: "
          f"{len(VARIANTS) * len(by_lead) - appended})")

    if not appended:
        print("No new issuances to emit.")
        return

    print(f"\n{'variant':<22} {'+':>3} {'high':>5} {'low':>5} {'precip':>7} {'prob':>5}")
    print("-" * 56)
    for i, lead in enumerate(sorted(by_lead)):
        for variant_name, _, _ in VARIANTS:
            days = outputs.get(variant_name, [])
            d = next((x for x in days if x["lead_days"] == lead), None)
            if not d:
                continue
            hi = f"{d['high']}°" if d['high'] is not None else "—"
            lo = f"{d['low']}°"  if d['low']  is not None else "—"
            pa = d.get("precip_amount")
            pa_s = f'{pa:.2f}"' if pa is not None else "—"
            pp = d.get("precip_prob")
            pp_s = f'{pp}%' if pp is not None else "—"
            print(f"{variant_name:<22} {lead:>3} {hi:>5} {lo:>5} {pa_s:>7} {pp_s:>5}")


if __name__ == "__main__":
    main()

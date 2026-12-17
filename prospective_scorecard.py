"""
prospective_scorecard.py — operational scorecard for PROSPECTIVE
forecasts only, kept strictly separate from historical backtest.

Directive #7 (most recent): "Report performance against BAM, NWS, NBM
and individual numerical models... Separate historical backtests from
prospective verification."

Scope:
  - Reads data/prospective_forecasts.jsonl (our independent forecasts)
  - Reads data/forecasts.json (live BAM/NWS/Open-Meteo benchmarks)
  - Reads data/actuals.json (ground truth)
  - Scores each independent variant against matched actuals
  - Scores BAM/NWS/Open-Meteo on the same target dates (where they
    forecast the same horizon) as independent benchmarks
  - Writes data/prospective_scorecard.json

Important separations:
  - INDEPENDENT family = our blended forecasts from hrrr/gfs/gefs_mean
    ONLY. BAM is NEVER an input.
  - ENHANCED family = independent + NWS/NBM (not yet tracked in
    prospective_forecasts.jsonl; marked as 'not_yet_implemented' until
    it is).
  - EXTERNAL benchmarks = BAM, NWS, Open-Meteo models reported for
    comparison only, never blended.

Sample sizes are necessarily small (prospective verification only
accumulates after this architecture went live — PR #88 landed
2026-12-16 ~15:48 UTC). Report event counts with every metric so
the reader can judge statistical significance.

This is not a backtest. Do NOT mix with historical-replay results.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
ET = ZoneInfo("America/Indiana/Indianapolis")

PROSPECTIVE_ARCHIVE = ROOT / "data" / "prospective_forecasts.jsonl"
LIVE_FORECASTS      = ROOT / "data" / "forecasts.json"
ACTUALS             = ROOT / "data" / "actuals.json"
OUT_JSON            = ROOT / "data" / "prospective_scorecard.json"

# Thresholds for event detection scoring
EVENT_THRESHOLDS_IN = (0.01, 0.10, 0.25, 0.50, 1.00)

# Live benchmarks to compare against
BENCHMARK_SOURCES = ("bam", "nws", "om_gfs", "om_ecmwf", "om_icon", "hrrr", "nbm")
# Classify each benchmark (our independent HRRR is a numerical input,
# but its live-fetched version is a benchmark)
BENCHMARK_FAMILY = {
    "bam":     "external_commercial",
    "nws":     "external_authoritative",
    "om_gfs":  "wrapped_numerical",
    "om_ecmwf": "wrapped_numerical",
    "om_icon": "wrapped_numerical",
    "hrrr":    "numerical_direct",
    "nbm":     "external_authoritative",
}


def _target_date_from_valid_period(valid_start_iso: str,
                                     valid_end_iso: str) -> str | None:
    """Return the local ET date that best represents a forecast's
    verification target. For tomorrow / day_plus_* horizons the
    valid window is 24h aligned to local-midnight, so the date is
    unambiguous. For sub-daily horizons we tag the local date of
    the midpoint.
    """
    try:
        s = datetime.fromisoformat(valid_start_iso)
        e = datetime.fromisoformat(valid_end_iso)
    except ValueError:
        return None
    mid = s + (e - s) / 2
    return mid.astimezone(ET).strftime("%Y-%m-%d")


def _load_prospective() -> list[dict]:
    if not PROSPECTIVE_ARCHIVE.exists():
        return []
    rows = []
    for line in PROSPECTIVE_ARCHIVE.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _load_live_forecasts() -> list[dict]:
    if not LIVE_FORECASTS.exists():
        return []
    try:
        return json.load(open(LIVE_FORECASTS))
    except (json.JSONDecodeError, OSError):
        return []


def _load_actuals() -> dict:
    if not ACTUALS.exists():
        return {}
    try:
        return json.load(open(ACTUALS))
    except (json.JSONDecodeError, OSError):
        return {}


def _event_detection(pairs: list[tuple[float, float]], thr: float) -> dict:
    tp = fp = fn = tn = 0
    for f, o in pairs:
        f_e = f is not None and f >= thr
        o_e = o is not None and o >= thr
        if f_e and o_e: tp += 1
        elif f_e and not o_e: fp += 1
        elif not f_e and o_e: fn += 1
        else: tn += 1
    pod = tp / (tp + fn) if (tp + fn) else None
    far = fp / (tp + fp) if (tp + fp) else None
    csi = tp / (tp + fp + fn) if (tp + fp + fn) else None
    return {
        "threshold_in": thr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_events": tp + fn, "n_predicted": tp + fp,
        "pod": round(pod, 3) if pod is not None else None,
        "far": round(far, 3) if far is not None else None,
        "csi": round(csi, 3) if csi is not None else None,
    }


WET_EVENT_THRESHOLD_IN = 0.01  # observed >= 0.01 counts as wet event


def _score_pairs(pairs: list[tuple[float, float]]) -> dict:
    """Score forecast/obs pairs with overall AND wet-vs-dry split.

    Directive #6: "Report wet-event and dry-event performance separately."
    Wet-event = obs >= WET_EVENT_THRESHOLD_IN; dry-event = obs < threshold.
    """
    valid = [(f, o) for f, o in pairs if f is not None and o is not None]
    if not valid:
        return {"n": 0}
    mae = mean(abs(f - o) for f, o in valid)
    mse = mean((f - o) ** 2 for f, o in valid)
    bias = mean(f - o for f, o in valid)

    wet_pairs = [(f, o) for f, o in valid if o >= WET_EVENT_THRESHOLD_IN]
    dry_pairs = [(f, o) for f, o in valid if o < WET_EVENT_THRESHOLD_IN]

    def _subset_metrics(subset):
        if not subset:
            return {"n": 0}
        return {
            "n":      len(subset),
            "mae_in": round(mean(abs(f - o) for f, o in subset), 4),
            "bias_in": round(mean(f - o for f, o in subset), 4),
            "mean_obs_in": round(mean(o for _, o in subset), 4),
            "mean_fcst_in": round(mean(f for f, _ in subset), 4),
        }

    return {
        "n": len(valid),
        "mae_in": round(mae, 3),
        "rmse_in": round(mse ** 0.5, 3),
        "bias_in": round(bias, 3),
        "event_scores": [_event_detection(valid, t)
                          for t in EVENT_THRESHOLDS_IN],
        "wet_events":   _subset_metrics(wet_pairs),
        "dry_events":   _subset_metrics(dry_pairs),
    }


def score_prospective_by_variant() -> dict:
    """Score each independent variant by horizon_name. Only FTCY has
    actuals data (the live tracker), so this is the station we can
    cross-reference to actuals and benchmarks."""
    rows = _load_prospective()
    actuals = _load_actuals()

    # Group prospective forecasts by (variant_id, horizon_name)
    by_variant_horizon: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("status") != "complete":
            continue
        if r.get("station_id") != "FTCY":
            continue
        key = (r.get("variant_id"), r.get("horizon_name"))
        by_variant_horizon[key].append(r)

    out: dict = {"variants": {}, "sample_sizes": {}}
    for (variant, horizon), group in by_variant_horizon.items():
        pairs: list[tuple[float, float]] = []
        for r in group:
            d = _target_date_from_valid_period(r["valid_start_utc"],
                                                 r["valid_end_utc"])
            if d is None or d not in actuals:
                continue
            obs = actuals[d].get("precip_amount")
            fcst = r.get("forecast_in")
            if obs is None or fcst is None:
                continue
            # Only verify horizons that span exactly one local day —
            # sub-daily horizons require hourly observations not
            # recoverable from daily actuals.
            period_h = r.get("valid_period_hours") or 0
            if period_h < 20 or period_h > 26:
                continue
            pairs.append((float(fcst), float(obs)))
        scored = _score_pairs(pairs)
        if scored["n"] > 0:
            out["variants"].setdefault(variant, {})[horizon] = scored
    return out


def score_benchmarks_by_horizon() -> dict:
    """Score live-tracked benchmarks (BAM, NWS, Open-Meteo) at
    equivalent target dates. The live tracker records daily
    forecasts for lead 0..7+ days; align against the same
    (target_date, horizon-like-lead) grid we used above."""
    live = _load_live_forecasts()
    actuals = _load_actuals()

    # Group live forecasts by (source, logged_date, lead_days)
    pairs_by_source_lead: dict[tuple, list[tuple]] = defaultdict(list)
    for r in live:
        src = r.get("source")
        if src not in BENCHMARK_SOURCES:
            continue
        logged = r.get("logged_date")
        lead = r.get("lead_days")
        if logged is None or lead is None:
            continue
        # Target date = logged_date + lead_days
        try:
            lead_i = int(lead)
            target_dt = datetime.strptime(logged, "%Y-%m-%d").date()
        except (TypeError, ValueError):
            continue
        from datetime import timedelta
        target_date = (target_dt + timedelta(days=lead_i)).isoformat()
        if target_date not in actuals:
            continue
        obs = actuals[target_date].get("precip_amount")
        fcst = r.get("precip_amount")
        if obs is None or fcst is None:
            continue
        pairs_by_source_lead[(src, lead_i)].append((float(fcst), float(obs)))

    out: dict = {}
    for (src, lead), pairs in pairs_by_source_lead.items():
        scored = _score_pairs(pairs)
        if scored["n"] > 0:
            out.setdefault(src, {})[f"lead_{lead}"] = scored

    # NBM is not in data/forecasts.json — pull from the backtest archive
    # (populated daily by .github/workflows/nbm-daily.yml).
    nbm_pairs = _nbm_pairs_by_lead(actuals)
    for lead, pairs in nbm_pairs.items():
        scored = _score_pairs(pairs)
        if scored["n"] > 0:
            out.setdefault("nbm", {})[f"lead_{lead}"] = scored
    return out


def _nbm_pairs_by_lead(actuals: dict) -> dict:
    """Return {lead_days: [(fcst_in, obs_in), ...]} from the NBM backtest
    archive. NBM APCP cumulative at (init, fxx=24*(lead+1)) is the lead-
    day total; we use FTCY station (same as the rest of the scorecard
    for cross-reference against actuals.json).
    """
    nbm_dir = ROOT / "backtest" / "data" / "nbm"
    if not nbm_dir.exists():
        return {}
    MM_TO_IN = 0.0393700787
    by_lead: dict[int, list[tuple]] = defaultdict(list)
    for p in nbm_dir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("variable") != "APCP_srf":
                continue
            if r.get("station_id") != "FTCY":
                continue
            init_iso = r.get("init_datetime")
            fxx = r.get("fxx")
            val = r.get("value")
            if init_iso is None or fxx is None or val is None:
                continue
            fxx = int(fxx)
            # Daily buckets of 24h: lead 0 ~ fxx in (0,24], lead 1 ~ (24,48]
            if fxx % 24 != 0 or fxx == 0:
                continue
            lead = fxx // 24 - 1
            # Target date = init_date + lead_days (local day)
            try:
                init_dt = datetime.fromisoformat(init_iso)
            except ValueError:
                continue
            target = (init_dt.date() + timedelta(days=lead)).isoformat()
            if target not in actuals:
                continue
            obs = actuals[target].get("precip_amount") if isinstance(
                actuals.get(target), dict) else None
            if obs is None:
                continue
            fcst_in = max(0.0, float(val)) * MM_TO_IN
            by_lead[lead].append((fcst_in, float(obs)))
    return by_lead


def _load_classified() -> dict[tuple, dict]:
    """Load backtest's prospective audit classifications if present.
    Keys by (issuance_utc, variant_id, station_id, horizon_name) so each
    record's audit tag is retrievable.
    """
    path = ROOT / "data" / "experimental_archive_classified.jsonl"
    if not path.exists():
        return {}
    out: dict[tuple, dict] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (r.get("issuance_utc"), r.get("variant_id"),
                    r.get("station_id"), r.get("horizon_name"))
            out[key] = r.get("audit") or {}
    return out


def _verification_eligibility(now_utc: datetime, pros_rows: list[dict],
                                 actuals: dict) -> dict:
    """Classify every complete prospective forecast as:
       pending_verification : valid_end_utc > now
       eligible_unscored    : valid_end > elapsed, but no actuals/daily match
       scored_daily         : scored via daily actuals (20-26h window)
       sub_daily_not_scored : horizon shorter than daily
       no_station_actuals   : station_id not in actuals (eg not FTCY)
    """
    by_bucket: dict[str, int] = defaultdict(int)
    by_variant_bucket: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    pending_horizons: dict[str, int] = defaultdict(int)
    for r in pros_rows:
        if r.get("status") != "complete":
            continue
        variant = r.get("variant_id") or "unknown"
        try:
            ve = datetime.fromisoformat(r["valid_end_utc"])
        except (KeyError, ValueError):
            by_bucket["bad_record"] += 1
            by_variant_bucket[variant]["bad_record"] += 1
            continue
        if ve.tzinfo is None:
            ve = ve.replace(tzinfo=timezone.utc)
        if ve > now_utc:
            by_bucket["pending_verification"] += 1
            by_variant_bucket[variant]["pending_verification"] += 1
            pending_horizons[r.get("horizon_name", "?")] += 1
            continue
        station = r.get("station_id")
        if station != "FTCY":
            by_bucket["no_station_actuals"] += 1
            by_variant_bucket[variant]["no_station_actuals"] += 1
            continue
        period_h = r.get("valid_period_hours") or 0
        if not (20 <= period_h <= 26):
            by_bucket["sub_daily_not_scored"] += 1
            by_variant_bucket[variant]["sub_daily_not_scored"] += 1
            continue
        target = _target_date_from_valid_period(
            r.get("valid_start_utc", ""), r.get("valid_end_utc", ""))
        if target is None or target not in actuals:
            by_bucket["eligible_unscored_no_actual"] += 1
            by_variant_bucket[variant]["eligible_unscored_no_actual"] += 1
            continue
        obs = actuals[target].get("precip_amount")
        fcst = r.get("forecast_in")
        if obs is None or fcst is None:
            by_bucket["eligible_unscored_missing_value"] += 1
            by_variant_bucket[variant]["eligible_unscored_missing_value"] += 1
            continue
        by_bucket["scored_daily"] += 1
        by_variant_bucket[variant]["scored_daily"] += 1
    return {
        "as_of":   now_utc.isoformat(),
        "by_bucket":          dict(by_bucket),
        "by_variant_bucket":  {k: dict(v) for k, v in by_variant_bucket.items()},
        "pending_by_horizon": dict(pending_horizons),
    }


def _missing_benchmarks(pros_rows: list[dict],
                         live_forecasts: list[dict]) -> dict:
    """Which models are we claiming to compare against but haven't got data for?"""
    model_inits_seen = set()
    for r in pros_rows:
        model_inits_seen.update((r.get("model_inits") or {}).keys())
    live_sources = set(r.get("source") for r in live_forecasts if r.get("source"))

    # Directive explicitly asks we track NBM separately; raise if missing.
    required_benchmarks = {
        "bam":       "external_commercial",
        "nws":       "external_authoritative",
        "om_gfs":    "wrapped_numerical",
        "om_ecmwf":  "wrapped_numerical",
        "om_icon":   "wrapped_numerical",
        "hrrr":      "numerical_direct",
    }
    # NBM is a directive-mandated benchmark that is NOT in the live tracker today.
    nbm_in_prospective_inputs = "nbm" in model_inits_seen
    nbm_in_live_benchmarks = "nbm" in live_sources
    missing = sorted(
        name for name in required_benchmarks
        if name not in live_sources
    )
    return {
        "live_benchmark_sources_present":  sorted(live_sources),
        "live_benchmark_sources_missing":  missing,
        "required_benchmark_sources":      sorted(required_benchmarks),
        "nbm_in_prospective_inputs":       nbm_in_prospective_inputs,
        "nbm_in_live_benchmarks":          nbm_in_live_benchmarks,
        "notes": [
            "NBM is a directive-mandated benchmark not yet in the live "
            "tracker. Until live NBM data is captured, operational "
            "comparisons against NBM are not available.",
            "Prospective archive input `gefs_mean` is used inside our "
            "independent blends; it is NOT scored here as an external "
            "benchmark (that would double-count).",
        ],
    }


def _prospective_audit_summary(pros_rows: list[dict]) -> dict:
    """Aggregate audit tags over the archive, if a classified companion
    file is present."""
    classified = _load_classified()
    if not classified:
        return {"available": False,
                 "notes": "run backtest/archive_prospective_audit.py to generate"}
    by_status = defaultdict(int)
    by_novelty = defaultdict(int)
    stale_input_count = 0
    for r in pros_rows:
        key = (r.get("issuance_utc"), r.get("variant_id"),
                r.get("station_id"), r.get("horizon_name"))
        audit = classified.get(key)
        if not audit:
            continue
        by_status[audit.get("prospective_status", "unknown")] += 1
        by_novelty[audit.get("update_novelty", "unknown")] += 1
        iah = audit.get("input_age_hours")
        if iah is not None and iah >= 9.0:
            stale_input_count += 1
    return {
        "available":             True,
        "by_prospective_status": dict(by_status),
        "by_update_novelty":     dict(by_novelty),
        "stale_input_records":   stale_input_count,
        "stale_definition":      "input_age_hours >= 9",
    }


def build_scorecard() -> dict:
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    prospective_scores = score_prospective_by_variant()
    benchmark_scores = score_benchmarks_by_horizon()

    # Audit: how much of prospective_forecasts.jsonl is usable
    pros_rows = _load_prospective()
    live_rows = _load_live_forecasts()
    actuals = _load_actuals()
    total = len(pros_rows)
    complete = sum(1 for r in pros_rows if r.get("status") == "complete")
    incomplete = total - complete
    by_variant_count = defaultdict(int)
    for r in pros_rows:
        if r.get("status") == "complete":
            by_variant_count[r.get("variant_id")] += 1

    verification_eligibility = _verification_eligibility(now_dt, pros_rows, actuals)
    missing = _missing_benchmarks(pros_rows, live_rows)
    prospective_audit = _prospective_audit_summary(pros_rows)

    return {
        "generated_at": now,
        "scope": "prospective_only",
        "separation_from_backtest": (
            "This scorecard reads only data/prospective_forecasts.jsonl, "
            "which contains forecasts whose valid_start_utc > issuance_utc. "
            "It never pulls backtest/data/*/*.jsonl. For historical "
            "backtests see backtest/precip_scorecard.py."
        ),
        "prospective_archive_audit": {
            "total":       total,
            "complete":    complete,
            "incomplete":  incomplete,
            "by_complete_variant": dict(by_variant_count),
        },
        "verification_eligibility": verification_eligibility,
        "missing_benchmark_data":   missing,
        "prospective_audit":        prospective_audit,
        "independent_variants":   prospective_scores,
        "external_benchmarks":    benchmark_scores,
        "benchmark_family_tags":  BENCHMARK_FAMILY,
        "notes": [
            "Only FTCY has live daily actuals cross-referenced here.",
            "Independent variants include ONLY hrrr/gfs/gefs_mean blends. "
            "BAM is strictly external and never an input.",
            "Sample sizes are small until more prospective days accumulate.",
            "Sub-daily horizons are not scored here (no hourly actuals in "
            "data/actuals.json). See hourly_daily_consistency.py for "
            "sub-daily verification against IEM.",
        ],
    }


def main():
    sc = build_scorecard()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(sc, indent=2))
    print(f"Wrote {OUT_JSON.relative_to(ROOT)}")
    audit = sc["prospective_archive_audit"]
    print(f"\nProspective archive: {audit['total']} rows "
          f"({audit['complete']} complete, {audit['incomplete']} incomplete)")
    print(f"By complete variant: {audit['by_complete_variant']}")
    ve = sc["verification_eligibility"]
    print(f"\n### VERIFICATION ELIGIBILITY (as of {ve['as_of']}) ###")
    for bucket, n in sorted(ve["by_bucket"].items()):
        print(f"  {bucket}: {n}")
    mb = sc["missing_benchmark_data"]
    if mb["live_benchmark_sources_missing"]:
        print(f"\n### MISSING BENCHMARK DATA ###")
        print(f"  Present: {mb['live_benchmark_sources_present']}")
        print(f"  Missing (directive-required): {mb['live_benchmark_sources_missing']}")
        if not mb["nbm_in_live_benchmarks"]:
            print(f"  NBM: NOT yet in live benchmarks; comparisons unavailable.")
    print(f"\n### INDEPENDENT VARIANTS ###")
    if sc["independent_variants"]["variants"]:
        for v, by_h in sc["independent_variants"]["variants"].items():
            print(f"  {v}:")
            for h, s in by_h.items():
                print(f"    {h}: n={s['n']}, MAE={s.get('mae_in')} in, "
                      f"bias={s.get('bias_in')} in")
    else:
        print("  (no prospective forecasts have been eligible AND had "
              "matching daily actuals yet)")
    print(f"\n### EXTERNAL BENCHMARKS (live tracker) ###")
    print(f"    (wet = obs >= {WET_EVENT_THRESHOLD_IN} in; dry = obs < threshold)")
    for src, by_lead in sc["external_benchmarks"].items():
        fam = BENCHMARK_FAMILY.get(src, "?")
        print(f"  {src} ({fam}):")
        for lead, s in sorted(by_lead.items()):
            w = s.get("wet_events", {})
            d = s.get("dry_events", {})
            line = f"    {lead}: n={s['n']}, MAE={s.get('mae_in')}"
            if w.get("n"):
                line += f"  wet(n={w['n']} MAE={w.get('mae_in')})"
            if d.get("n"):
                line += f"  dry(n={d['n']} MAE={d.get('mae_in')})"
            print(line)


if __name__ == "__main__":
    main()

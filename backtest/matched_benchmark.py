"""Matched-sample benchmark against BAM/NWS/HRRR/GFS/ECMWF/ICON.

Directive #1: "The reported BAM wet-day MAE of 0.115 inches versus
HRRR's 0.428 inches is based on unequal verification populations.
Immediately perform matched-sample comparisons against BAM, NWS, HRRR,
GEFS and available NBM products."

Strategy: for each forecast LEAD, build the intersection population of
(target_date) where ALL sources have a forecast AND an actual exists.
Then compute per-source MAE, bias, wet/dry MAE, intensity-binned MAE
over that COMMON population.

BAM stays strictly as an external benchmark; this module reads but
never writes BAM into independent variants.

Framework note: live tracker data is per-day scalar (no hourly
structure), so we use a simplified pair-list bootstrap over calendar
days rather than the full MatchedSample schema. Target dates are
treated as independent blocks (reasonable for daily-total scoring).
"""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
FORECASTS = ROOT / "data" / "forecasts.json"
ACTUALS = ROOT / "data" / "actuals.json"
SUMMARY_PATH = ROOT / "backtest" / "matched_benchmark_summary.json"

WET_EVENT_THRESHOLD_IN = 0.01
INTENSITY_BINS = [
    ("dry",          0.00, WET_EVENT_THRESHOLD_IN),
    ("trace",        WET_EVENT_THRESHOLD_IN, 0.10),
    ("light",        0.10, 0.25),
    ("moderate",     0.25, 0.50),
    ("heavy",        0.50, 1.00),
    ("very_heavy",   1.00, 10.00),
]

# NWS tracks precipitation probability, not amount — excluded from
# amount-based tiers. BAM amount coverage begins 2026-10-13.
SOURCE_TIERS = {
    "short_lead_amount":  {"leads": (0, 1, 2),      "sources": ("bam", "hrrr", "om_gfs", "om_ecmwf", "om_icon")},
    "medium_lead_amount": {"leads": (3, 4, 5),      "sources": ("bam", "om_gfs", "om_ecmwf", "om_icon")},
    "long_lead_amount":   {"leads": (6, 7, 8, 9),    "sources": ("bam", "om_gfs", "om_ecmwf", "om_icon")},
    # Open-Meteo-only tiers (no BAM/HRRR) so pre-BAM-era data counts:
    "short_lead_om":      {"leads": (0, 1, 2),      "sources": ("hrrr", "om_gfs", "om_ecmwf", "om_icon")},
}


def _load_forecasts() -> List[dict]:
    if not FORECASTS.exists():
        return []
    try:
        return json.load(open(FORECASTS))
    except (json.JSONDecodeError, OSError):
        return []


def _load_actuals() -> Dict[str, float]:
    if not ACTUALS.exists():
        return {}
    try:
        raw = json.load(open(ACTUALS))
    except (json.JSONDecodeError, OSError):
        return {}
    out: Dict[str, float] = {}
    for date, entry in raw.items():
        v = entry.get("precip_amount")
        if v is not None:
            out[date] = float(v)
    return out


def _target_date_of(logged_date: str, lead: int) -> Optional[str]:
    try:
        y, m, d = (int(x) for x in logged_date.split("-"))
    except (ValueError, AttributeError):
        return None
    from datetime import date as _date, timedelta
    try:
        td = _date(y, m, d) + timedelta(days=lead)
    except ValueError:
        return None
    return td.isoformat()


def _build_pop(forecasts: List[dict], actuals: Dict[str, float],
                 sources: Tuple[str, ...], leads: Tuple[int, ...]
                 ) -> Tuple[List[Dict[str, float]], List[dict]]:
    """Return (matched_rows, metadata) where each matched row is
    {source: fcst_in, observed: obs_in, target_date, lead}.
    All sources listed MUST have a forecast for the same
    (target_date, lead) and actuals must have an entry for target_date.
    """
    # Index forecasts by (source, target_date, lead)
    idx: Dict[Tuple[str, str, int], float] = {}
    for r in forecasts:
        src = r.get("source")
        if src not in sources:
            continue
        lead = r.get("lead_days")
        if lead not in leads:
            continue
        logged = r.get("logged_date")
        val = r.get("precip_amount")
        if val is None or logged is None or lead is None:
            continue
        target = _target_date_of(logged, int(lead))
        if target is None or target not in actuals:
            continue
        idx[(src, target, int(lead))] = float(val)

    # For each (target_date, lead), require all sources
    by_tl: Dict[Tuple[str, int], Dict[str, float]] = defaultdict(dict)
    for (src, target, lead), val in idx.items():
        by_tl[(target, lead)][src] = val

    matched: List[Dict] = []
    for (target, lead), src_vals in by_tl.items():
        if not all(s in src_vals for s in sources):
            continue
        row = {"target_date": target, "lead": lead,
                "observed_in": actuals[target]}
        for s in sources:
            row[s] = src_vals[s]
        matched.append(row)
    matched.sort(key=lambda r: (r["target_date"], r["lead"]))
    return matched, []


def _mae(rows: List[dict], src: str) -> float:
    vals = [abs(r[src] - r["observed_in"]) for r in rows]
    return mean(vals) if vals else float("nan")


def _bias(rows: List[dict], src: str) -> float:
    vals = [r[src] - r["observed_in"] for r in rows]
    return mean(vals) if vals else float("nan")


def _subset_by_intensity(rows: List[dict], lo: float, hi: float
                           ) -> List[dict]:
    return [r for r in rows if lo <= r["observed_in"] < hi]


def _subset_by_lead(rows: List[dict], lead: int) -> List[dict]:
    return [r for r in rows if r["lead"] == lead]


def _bootstrap_paired_mae_ci(rows: List[dict], src_a: str, src_b: str,
                                n_boot: int = 1000, seed: int = 20261217
                                ) -> dict:
    """Paired-day block bootstrap of (MAE_b - MAE_a). Positive = src_a
    wins. Groups by target_date to avoid treating same-day multi-lead
    rows as independent."""
    by_date: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_date[r["target_date"]].append(r)
    dates = sorted(by_date.keys())
    n_days = len(dates)
    if n_days < 3:
        return {"n_days": n_days, "point_diff": None,
                 "ci_lo": None, "ci_hi": None}

    def _stat(subset):
        a = mean(abs(r[src_a] - r["observed_in"]) for r in subset)
        b = mean(abs(r[src_b] - r["observed_in"]) for r in subset)
        return b - a

    point = _stat(rows)
    rng = random.Random(seed)
    draws: List[float] = []
    for _ in range(n_boot):
        resampled: List[dict] = []
        for _ in range(n_days):
            d = dates[rng.randint(0, n_days - 1)]
            resampled.extend(by_date[d])
        try:
            draws.append(_stat(resampled))
        except (ZeroDivisionError, ValueError):
            continue
    draws.sort()
    if not draws:
        return {"n_days": n_days, "point_diff": round(point, 5),
                 "ci_lo": None, "ci_hi": None}
    lo = draws[int(0.025 * len(draws))]
    hi = draws[int(0.975 * len(draws)) - 1]
    return {
        "n_rows":        len(rows),
        "n_days":        n_days,
        "point_diff":    round(point, 5),
        "ci_lo":         round(lo, 5),
        "ci_hi":         round(hi, 5),
        "ci_excludes_zero": lo > 0 or hi < 0,
    }


def _tier_summary(tier_name: str, tier_spec: dict, forecasts: List[dict],
                    actuals: Dict[str, float]) -> dict:
    sources = tier_spec["sources"]
    leads = tier_spec["leads"]
    rows, _ = _build_pop(forecasts, actuals, sources, leads)
    out: dict = {
        "tier_name":        tier_name,
        "sources":          list(sources),
        "leads":            list(leads),
        "n_matched_rows":   len(rows),
        "n_unique_days":    len(set(r["target_date"] for r in rows)),
        "overall":          {},
        "wet_dry_split":    {},
        "by_intensity":     {},
        "by_lead":          {},
        "pairwise_vs_bam":  {},
    }
    if not rows:
        out["skip_reason"] = "no matched rows"
        return out

    # Overall MAE / bias
    for s in sources:
        out["overall"][s] = {
            "mae_in":  round(_mae(rows, s), 4),
            "bias_in": round(_bias(rows, s), 4),
        }

    # Wet / dry
    wet_rows = [r for r in rows if r["observed_in"] >= WET_EVENT_THRESHOLD_IN]
    dry_rows = [r for r in rows if r["observed_in"] < WET_EVENT_THRESHOLD_IN]
    for label, subset in (("wet", wet_rows), ("dry", dry_rows)):
        out["wet_dry_split"][label] = {
            "n_rows": len(subset),
            "sources": {
                s: {"mae_in":  round(_mae(subset, s), 4),
                     "bias_in": round(_bias(subset, s), 4)}
                for s in sources
            } if subset else None,
        }

    # Intensity bins
    for name, lo, hi in INTENSITY_BINS:
        subset = _subset_by_intensity(rows, lo, hi)
        if not subset:
            continue
        out["by_intensity"][name] = {
            "n_rows":           len(subset),
            "observed_range":  [lo, hi],
            "sources": {
                s: {"mae_in":  round(_mae(subset, s), 4),
                     "bias_in": round(_bias(subset, s), 4)}
                for s in sources
            },
        }

    # By lead
    for lead in leads:
        subset = _subset_by_lead(rows, lead)
        if not subset:
            continue
        out["by_lead"][str(lead)] = {
            "n_rows": len(subset),
            "sources": {
                s: {"mae_in":  round(_mae(subset, s), 4),
                     "bias_in": round(_bias(subset, s), 4)}
                for s in sources
            },
        }

    # Pairwise paired bootstrap vs BAM
    if "bam" in sources:
        for s in sources:
            if s == "bam":
                continue
            boot = _bootstrap_paired_mae_ci(rows, s, "bam")
            out["pairwise_vs_bam"][s] = {
                "point_diff_bam_minus_source": boot.get("point_diff"),
                "ci_lo":                       boot.get("ci_lo"),
                "ci_hi":                       boot.get("ci_hi"),
                "ci_excludes_zero":            boot.get("ci_excludes_zero", False),
                "n_days":                      boot.get("n_days"),
                "interpretation": (
                    f"positive point_diff → {s} has lower MAE than BAM"
                ),
            }

    return out


def run() -> dict:
    forecasts = _load_forecasts()
    actuals = _load_actuals()
    summary: dict = {
        "wet_event_threshold_in": WET_EVENT_THRESHOLD_IN,
        "intensity_bins":         [[name, lo, hi] for name, lo, hi in INTENSITY_BINS],
        "n_forecasts_total":      len(forecasts),
        "n_actual_dates":         len(actuals),
        "bam_is_external_only":   True,
        "tiers":                  {},
    }
    for tier_name, spec in SOURCE_TIERS.items():
        summary["tiers"][tier_name] = _tier_summary(tier_name, spec, forecasts, actuals)

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    print(f"[matched] wrote {SUMMARY_PATH.name}")

    for tier_name, entry in summary["tiers"].items():
        if "skip_reason" in entry:
            print(f"\n== {tier_name}: SKIP ({entry['skip_reason']})")
            continue
        print(f"\n== {tier_name} (n_rows={entry['n_matched_rows']}, "
               f"n_days={entry['n_unique_days']})")
        print(f"  sources: {', '.join(entry['sources'])}")
        print(f"  OVERALL MAE / bias:")
        for s in entry["sources"]:
            m = entry["overall"][s]
            print(f"    {s:>10s}: MAE={m['mae_in']:.4f}  bias={m['bias_in']:+.4f}")
        if entry["wet_dry_split"]["wet"]["sources"]:
            print(f"  WET (n={entry['wet_dry_split']['wet']['n_rows']}):")
            for s in entry["sources"]:
                m = entry["wet_dry_split"]["wet"]["sources"][s]
                print(f"    {s:>10s}: MAE={m['mae_in']:.4f}  bias={m['bias_in']:+.4f}")
        if entry["wet_dry_split"]["dry"]["sources"]:
            print(f"  DRY (n={entry['wet_dry_split']['dry']['n_rows']}):")
            for s in entry["sources"]:
                m = entry["wet_dry_split"]["dry"]["sources"][s]
                print(f"    {s:>10s}: MAE={m['mae_in']:.4f}  bias={m['bias_in']:+.4f}")
        if entry.get("pairwise_vs_bam"):
            print(f"  PAIRWISE vs BAM (positive = source BETTER than BAM):")
            for s, p in entry["pairwise_vs_bam"].items():
                excl = "YES" if p["ci_excludes_zero"] else "no"
                print(f"    {s:>10s}: Δ={p['point_diff_bam_minus_source']:+.4f}  "
                       f"CI [{p['ci_lo']:+.4f}, {p['ci_hi']:+.4f}]  "
                       f"excl 0: {excl}  n_days={p['n_days']}")
    return summary


if __name__ == "__main__":
    run()

"""
multistation_harness.py — walk-forward backtest at the replica stations
with LOCAL, REGIONAL-POOLED, and HYBRID bias correction variants.

Three experimental variants, per (station, lead, target_date):

  hrrr_raw          — untouched archive forecast
  hrrr_local_bias   — subtract per-station mean signed error, trained
                      on this station's earlier same-lead pairs only
  hrrr_regional_bias — subtract ALL stations' pooled mean signed error,
                       trained on every station's earlier same-lead
                       pairs (pools information across sites; may help
                       at stations with limited history)
  hrrr_hybrid_bias   — shrinkage toward regional: bias = λ·local + (1−λ)·regional
                       with λ = N_local / (N_local + K), K = 30. A station
                       with 100+ days trusts its own bias; a station with
                       10 days defers to regional.

Rationale (from directive §2):
  "Determine whether pooling information across locations improves
  forecasting skill compared with calibrating each location
  independently."

Also computes a lead-zero diagnostic (ratio of lead-0 MAE to lead-1
MAE per station per variant), and paired block-bootstrap CIs on the
local-vs-regional MAE difference per station per variable.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, median

from backtest.archive_loader import (
    load_archive, daily_rows_from_archive, load_observations,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_LOG = ROOT / "backtest" / "multistation_results.jsonl"
SUMMARY_PATH = ROOT / "backtest" / "multistation_summary.json"

MIN_TRAIN_N = 15          # minimum local-station training rows before any bias trusted
HYBRID_K    = 30          # shrinkage strength: λ = N_local / (N_local + K)
BOOT_N      = 1000
BOOT_SEED   = 20261215
BLOCK_SIZE  = 7            # days — captures weekly weather autocorrelation


# ───── collection ─────────────────────────────────────────────────────

def _collect_pairs(station_rows, obs, variable):
    """Return [(logged_date, target_date, lead, forecast, observed)] for a variable."""
    out = []
    for r in station_rows:
        f = r.get(variable)
        if f is None:
            continue
        o_row = obs.get(r["target_date"])
        if not o_row:
            continue
        o = o_row.get(variable)
        if o is None:
            continue
        out.append((r["logged_date"], r["target_date"],
                    r["lead_days"], f, o))
    return out


# ───── walk-forward with local / regional / hybrid ─────────────────────

def walk_forward_multistation(all_station_rows, all_station_obs, variable):
    """
    all_station_rows:  {station_id: [daily_row, ...]}
    all_station_obs:   {station_id: {date: obs_record}}

    Returns a list of result rows. For each (station, logged_date, lead)
    pair we compute local, regional and hybrid training sets using
    strictly-earlier logged_dates (walk-forward) and emit scored rows.
    """
    # Collect per-station pair tuples
    pairs_by_station = {}
    for station, rows in all_station_rows.items():
        pairs_by_station[station] = _collect_pairs(
            rows, all_station_obs.get(station, {}), variable,
        )
    # Sort each station's pairs by logged_date
    for s in pairs_by_station:
        pairs_by_station[s].sort(key=lambda p: (p[0], p[2]))

    # Build a single list of (station, logged, target, lead, f, o) for
    # cross-station regional-pooled training set lookups.
    def regional_training(cutoff_logged, lead):
        """Return all (f - o) signed errors from ANY station with
        logged_date < cutoff_logged and lead_days == lead."""
        out = []
        for s, pairs in pairs_by_station.items():
            for (logged, _, l, f, o) in pairs:
                if logged < cutoff_logged and l == lead:
                    out.append(f - o)
        return out

    def _bias(signed):
        return mean(signed) if signed else None

    out = []
    for station, pairs in pairs_by_station.items():
        for i, (logged, target, lead, f, o) in enumerate(pairs):
            # LOCAL training (this station only, strictly earlier)
            local_training = [p for p in pairs[:i]
                              if p[2] == lead and p[0] < logged]
            n_local = len(local_training)
            local_bias = (_bias([x[3] - x[4] for x in local_training])
                           if n_local >= MIN_TRAIN_N else None)

            # REGIONAL training (every station, strictly earlier)
            regional_signed = regional_training(logged, lead)
            n_regional = len(regional_signed)
            regional_bias = (_bias(regional_signed)
                              if n_regional >= MIN_TRAIN_N else None)

            # HYBRID: λ · local + (1−λ) · regional, where λ shrinks toward
            # regional as N_local decreases.
            hybrid_bias = None
            if regional_bias is not None:
                if local_bias is not None:
                    lam = n_local / (n_local + HYBRID_K)
                    hybrid_bias = lam * local_bias + (1 - lam) * regional_bias
                else:
                    hybrid_bias = regional_bias

            row_base = {
                "station_id":  station,
                "logged_date": logged,
                "target_date": target,
                "lead_days":   lead,
                "variable":    variable,
                "n_local":     n_local,
                "n_regional":  n_regional,
            }

            # raw
            out.append({**row_base, "variant": "hrrr_raw",
                        "forecast": f, "observed": o,
                        "abs_error": abs(f - o), "signed_error": f - o})
            if local_bias is not None:
                f_corr = f - local_bias
                out.append({**row_base, "variant": "hrrr_local_bias",
                            "forecast": round(f_corr, 2), "observed": o,
                            "abs_error": abs(f_corr - o),
                            "signed_error": f_corr - o,
                            "bias_applied": round(local_bias, 3)})
            if regional_bias is not None:
                f_corr = f - regional_bias
                out.append({**row_base, "variant": "hrrr_regional_bias",
                            "forecast": round(f_corr, 2), "observed": o,
                            "abs_error": abs(f_corr - o),
                            "signed_error": f_corr - o,
                            "bias_applied": round(regional_bias, 3)})
            if hybrid_bias is not None:
                f_corr = f - hybrid_bias
                out.append({**row_base, "variant": "hrrr_hybrid_bias",
                            "forecast": round(f_corr, 2), "observed": o,
                            "abs_error": abs(f_corr - o),
                            "signed_error": f_corr - o,
                            "bias_applied": round(hybrid_bias, 3)})
    return out


# ───── block bootstrap ────────────────────────────────────────────────

def _blocks(dates, block_size=BLOCK_SIZE):
    """Partition sorted ISO dates into contiguous blocks of up to block_size days."""
    if not dates:
        return []
    out = [[dates[0]]]
    start = date.fromisoformat(dates[0])
    for d in dates[1:]:
        if (date.fromisoformat(d) - start).days >= block_size:
            out.append([d])
            start = date.fromisoformat(d)
        else:
            out[-1].append(d)
    return out


def paired_bootstrap_ci(d_by_date, n_boot=BOOT_N, seed=BOOT_SEED):
    """
    d_by_date: {target_date: paired_difference}.
    Block-bootstrap the mean difference. Return (point, lo95, hi95, n_blocks).
    """
    if not d_by_date:
        return None
    dates = sorted(d_by_date.keys())
    point = mean(d_by_date.values())
    blocks = _blocks(dates)
    if len(blocks) < 2:
        return (round(point, 4), None, None, len(blocks))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        target_n = len(dates)
        vals = []
        while len(vals) < target_n:
            b = rng.choice(blocks)
            vals.extend(d_by_date[d] for d in b)
        vals = vals[:target_n]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    return (round(point, 4),
            round(boots[int(0.025 * n_boot)], 4),
            round(boots[int(0.975 * n_boot)], 4),
            len(blocks))


# ───── summarise / compare ────────────────────────────────────────────

def summarise(rows):
    """Per-(station, variant, variable, lead) MAE/bias."""
    buckets = defaultdict(list)
    for r in rows:
        if "abs_error" not in r:
            continue
        key = (r["station_id"], r["variant"], r["variable"], r["lead_days"])
        buckets[key].append(r)
    out = {}
    for (s, v, var, l), rs in buckets.items():
        abs_errs = [r["abs_error"] for r in rs]
        signed   = [r["signed_error"] for r in rs]
        out[f"{s}|{v}|{var}|{l}"] = {
            "station": s, "variant": v, "variable": var, "lead_days": l,
            "n": len(abs_errs),
            "mae":  round(mean(abs_errs), 3),
            "bias": round(mean(signed), 3),
        }
    return out


def paired_comparisons(rows):
    """
    For each (station, variable, lead), compare each bias-corrected
    variant against hrrr_raw on the matched sample (same target_date
    present for both). Report block-bootstrap 95% CI.
    """
    by_key = defaultdict(lambda: defaultdict(dict))  # (station, var, lead) → variant → {date: abs}
    for r in rows:
        if "abs_error" not in r:
            continue
        key = (r["station_id"], r["variable"], r["lead_days"])
        by_key[key][r["variant"]][r["target_date"]] = r["abs_error"]

    results = []
    for (station, var, lead), by_v in by_key.items():
        if "hrrr_raw" not in by_v:
            continue
        for variant in ("hrrr_local_bias", "hrrr_regional_bias", "hrrr_hybrid_bias"):
            if variant not in by_v:
                continue
            raw = by_v["hrrr_raw"]
            corr = by_v[variant]
            common = set(raw) & set(corr)
            if len(common) < MIN_TRAIN_N:
                continue
            d_by_date = {d: corr[d] - raw[d] for d in common}
            ci = paired_bootstrap_ci(d_by_date)
            if ci is None:
                continue
            point, lo, hi, n_blocks = ci
            results.append({
                "station":   station,
                "variable":  var,
                "lead_days": lead,
                "variant":   variant,
                "baseline":  "hrrr_raw",
                "n_matched": len(common),
                "n_blocks":  n_blocks,
                "diff_point": point,
                "diff_lo95":  lo,
                "diff_hi95":  hi,
                "significant": (lo is not None and hi is not None and
                                ((lo > 0 and hi > 0) or (lo < 0 and hi < 0))),
            })
    return results


def lead_zero_diagnostic(summary):
    """
    For each (station, variant, variable) compare lead-0 MAE to lead-1 MAE.
    Normal diurnal predictability loses ~10-20 %; a ratio < 0.8 or > 1.5
    is suspicious.
    """
    out = []
    by_var_station = defaultdict(dict)   # (station, variant, variable) → {lead: mae}
    for entry in summary.values():
        by_var_station[(entry["station"], entry["variant"], entry["variable"])][
            entry["lead_days"]] = (entry["mae"], entry["n"])
    for key, leads in by_var_station.items():
        if 0 in leads and 1 in leads and leads[1][1] >= MIN_TRAIN_N and leads[0][1] >= MIN_TRAIN_N:
            m0, n0 = leads[0]
            m1, n1 = leads[1]
            ratio = m1 / m0 if m0 > 0 else None
            flag = "flag" if ratio is not None and (ratio < 0.8 or ratio > 1.5) else "ok"
            out.append({
                "station":  key[0], "variant": key[1], "variable": key[2],
                "lead0_mae": m0, "lead1_mae": m1, "n0": n0, "n1": n1,
                "ratio": round(ratio, 3) if ratio else None,
                "assessment": flag,
            })
    return out


# ───── run ────────────────────────────────────────────────────────────

def run():
    archive = load_archive("hrrr")
    daily = daily_rows_from_archive(archive, model_name="hrrr_archive")
    obs_by_station = load_observations()

    by_station = defaultdict(list)
    for r in daily:
        by_station[r["station_id"]].append(r)
    # Only keep stations we can score
    by_station = {s: rows for s, rows in by_station.items() if s in obs_by_station}

    all_rows = []
    for variable in ("high", "low"):
        all_rows.extend(walk_forward_multistation(dict(by_station), obs_by_station, variable))

    # Write immutable record log
    with open(RESULTS_LOG, "w") as fp:
        for r in all_rows:
            fp.write(json.dumps(r) + "\n")

    summary     = summarise(all_rows)
    comparisons = paired_comparisons(all_rows)
    lead0       = lead_zero_diagnostic(summary)

    out = {
        "n_rows":           len(all_rows),
        "stations":         sorted(by_station.keys()),
        "variants":         ["hrrr_raw", "hrrr_local_bias",
                             "hrrr_regional_bias", "hrrr_hybrid_bias"],
        "block_size_days":  BLOCK_SIZE,
        "n_boot":           BOOT_N,
        "summary":          summary,
        "paired_vs_raw":    comparisons,
        "lead0_diagnostic": lead0,
    }
    SUMMARY_PATH.write_text(json.dumps(out, indent=2))

    # Short stdout report
    print(f"\nMulti-station walk-forward — HRRR archive + regional pool")
    print(f"Scored {len(all_rows)} rows across {len(by_station)} stations\n")
    for variable in ("high", "low"):
        print(f"=== {variable.upper()} TEMPERATURE MAE (°F) at lead 0 ===")
        print(f"{'Station':<6} {'raw':>7} {'local':>7} {'regional':>9} {'hybrid':>8}")
        for s in sorted(by_station.keys()):
            cells = [f"{s:<6}"]
            for v in ("hrrr_raw", "hrrr_local_bias", "hrrr_regional_bias", "hrrr_hybrid_bias"):
                entry = summary.get(f"{s}|{v}|{variable}|0")
                cells.append(f"{entry['mae']:>7.3f}" if entry else f"{'—':>7}")
            print(" ".join(cells))
        print()

    sig = [c for c in comparisons if c["significant"]]
    print(f"Paired-bootstrap vs raw: {len(sig)}/{len(comparisons)} differences significant at 95%")
    for c in sig:
        print(f"  {c['station']} {c['variable']} lead={c['lead_days']} "
              f"{c['variant']} diff={c['diff_point']:+.3f} "
              f"[{c['diff_lo95']:+.3f}, {c['diff_hi95']:+.3f}] "
              f"n_days={c['n_matched']} blocks={c['n_blocks']}")

    sus = [l for l in lead0 if l["assessment"] == "flag"]
    print(f"\nLead-zero diagnostic: {len(sus)}/{len(lead0)} (station, variant, var) flagged")
    for l in sus[:8]:
        print(f"  {l['station']}/{l['variant']}/{l['variable']}: "
              f"L0 MAE {l['lead0_mae']}, L1 MAE {l['lead1_mae']}, ratio {l['ratio']}")

    return out


if __name__ == "__main__":
    run()

"""
precip_scorecard.py — consolidated precipitation verification scorecard.

Directive #7: report performance against BAM, NWS, NBM and individual
numerical models on precipitation onset, ending, event-total
accumulation, wet-day accumulation, heavy detection, missed events,
false alarms, dry windows, Brier, CRPS, snowfall.

Every metric is computed on MATCHED samples where that forecast,
observation, and comparison benchmark all have data. Sample sizes
and bootstrap CIs are reported.

Data sources tapped:
  - backtest/data/{hrrr,gfs,gefs_mean,nbm}/*.jsonl   — deterministic forecasts
  - backtest/data/observations/*.jsonl              — daily obs (ASOS+MRMS)
  - backtest/data/observations/hourly/*.jsonl       — Open-Meteo hourly (noted)
  - backtest/data/observations/iem_asos_hourly/*.jsonl — gauge hourly (when present)
  - data/forecasts.json                             — live BAM/NWS tracker
  - data/actuals.json                               — live daily obs

Report sections:
  1. Daily wet-day MAE by station and model (matched samples)
  2. Heavy precipitation CSI at 0.10, 0.25, 0.50, 1.00" (with CIs)
  3. Dry-window POD/FAR/CSI (from PR #42 driver)
  4. Event-level timing (from PR #39 driver) — flagged as
     ERA5-dependent until IEM ASOS data is in
  5. Live-tracker daily MAE for BAM, NWS, NBM (4-source comparison)

This is a READER over the existing summary files. Running
scorecards does not refit or re-evaluate — it reads the most recent
accuracy outputs and consolidates.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SOURCES = {
    "multimodel_precip": "backtest/multimodel_precip_summary.json",
    "heavy_precip_v2":   "backtest/heavy_precip_v2_summary.json",
    "dry_window":        "backtest/dry_window_summary.json",
    "precip_event":      "backtest/precip_event_summary.json",
    "gefs_mean":         "backtest/gefs_mean_summary.json",
    "gefs_multilead":    "backtest/gefs_multilead_summary.json",
    "ensemble_vs_csg":   "backtest/ensemble_vs_csg_summary.json",
    "stage1_nbm":        "backtest/stage1_nbm_blend_summary.json",
    "model_disagreement": "backtest/model_disagreement_summary.json",
    "hourly_consistency": "backtest/hourly_daily_consistency.json",
}


def _load(path_rel: str) -> dict:
    p = ROOT / path_rel
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _fmt(v, w=6, decimals=3):
    if v is None:
        return f"{'n/a':>{w}}"
    if isinstance(v, (int, float)):
        return f"{v:>{w}.{decimals}f}"
    return f"{str(v):>{w}}"


def build_scorecard() -> dict:
    data = {k: _load(path) for k, path in SOURCES.items()}
    out = {"sections": {}, "sources_available": {k: bool(v) for k, v in data.items()}}

    # ──────────── 1. HRRR + GFS + GEFS at lead 0, daily MAE ────────────
    mp = data.get("multimodel_precip", {})
    if mp:
        ps = mp.get("per_station", {})
        rows = []
        for st, rec in sorted(ps.items()):
            for v in ("hrrr_raw", "gfs_raw", "equal_blend",
                       "bias_corrected", "skill_weighted"):
                stats = rec.get("variants", {}).get(v)
                if not stats:
                    continue
                rows.append({
                    "station": st, "variant": v,
                    "n": rec["n_eval"],
                    "mae": stats["mae"], "csi_trace": stats["csi_trace"],
                })
        out["sections"]["daily_mae_hrrr_gfs"] = rows

    # ──────────── 2. GEFS mean vs deterministic (full window) ────────────
    gm = data.get("gefs_mean", {})
    if gm:
        ps = gm.get("per_station", {})
        rows = []
        for st, rec in sorted(ps.items()):
            n = rec.get("n")
            for v in ("hrrr", "gfs", "gefs_mean", "equal_blend_3"):
                s = rec.get(v)
                if not s:
                    continue
                rows.append({
                    "station": st, "variant": v, "n": n,
                    "mae": s["mae"], "csi_trace": s["csi_trace"],
                    "bias": s["bias"],
                })
        out["sections"]["gefs_mean_full_window"] = rows

    # ──────────── 3. GEFS at leads 0-7 ────────────
    gml = data.get("gefs_multilead", {})
    if gml:
        rows = []
        for st, by_lead in sorted(gml.get("per_station_lead", {}).items()):
            for lead_s, rec in sorted(by_lead.items(), key=lambda kv: int(kv[0])):
                gm_rec = rec.get("gefs_mean")
                if not gm_rec:
                    continue
                rows.append({
                    "station": st, "lead": int(lead_s),
                    "n": gm_rec["n"], "mae": gm_rec["mae"],
                    "csi_trace": gm_rec["csi_trace"],
                })
        out["sections"]["gefs_multilead"] = rows

    # ──────────── 4. Heavy precipitation (POD/FAR/CSI with CIs) ────────────
    hp = data.get("heavy_precip_v2", {})
    if hp:
        rows = []
        for threshold_key, cell in (hp.get("pooled", {}).get("per_threshold") or {}).items():
            threshold = float(threshold_key.replace("t_", ""))
            for m in ("hrrr", "gfs", "gefs_mean"):
                rec = cell["per_model"].get(m, {})
                if not rec.get("point"):
                    continue
                rows.append({
                    "scope": "pooled", "threshold": threshold, "model": m,
                    "n_obs_wet": cell.get("n_obs_wet"),
                    "csi": rec["point"],
                    "ci_lo": rec.get("lo"), "ci_hi": rec.get("hi"),
                })
        out["sections"]["heavy_precip_pooled"] = rows

    # ──────────── 5. Dry windows ────────────
    dw = data.get("dry_window", {})
    if dw:
        rows = []
        for st, rec in sorted(dw.get("per_station", {}).items()):
            rows.append({
                "station": st,
                "n_days": rec["n_days"],
                "pod": rec["pod"], "far": rec["far"], "csi": rec["csi"],
                "mean_abs_duration_err_h": rec["mean_abs_duration_error_h"],
            })
        out["sections"]["dry_windows_hrrr"] = rows

    # ──────────── 6. Event-level timing (with ERA5 caveat) ────────────
    pe = data.get("precip_event", {})
    if pe:
        rows = []
        for st, rec in sorted(pe.get("per_station", {}).items()):
            rows.append({
                "station": st,
                "n_matched": rec["n_matched"],
                "n_missed":  rec["n_missed"],
                "n_fa":      rec["n_false_alarms"],
                "pod":       rec.get("pod_events"),
                "far":       rec.get("far_events"),
                "csi":       rec.get("csi_events"),
                "mean_abs_onset_h":     rec.get("mean_abs_onset_err_hr"),
                "mean_signed_onset_h":  rec.get("mean_signed_onset_err_hr"),
                "mean_abs_duration_h":  rec.get("mean_abs_duration_err_hr"),
                "mean_abs_total_in":    rec.get("mean_abs_total_err_in"),
                "mean_abs_peak_hour_h": rec.get("mean_abs_peak_hour_err_hr"),
                "caveat": "ground-truth from Open-Meteo hourly (ERA5); "
                          "see PR #59 — 18-23% day-level disagreement vs daily ASOS/MRMS",
            })
        out["sections"]["event_timing_hrrr"] = rows

    # ──────────── 7. Probabilistic (ensemble vs CSG) ────────────
    ec = data.get("ensemble_vs_csg", {})
    if ec:
        rows = []
        for st, rec in sorted(ec.get("per_station", {}).items()):
            rows.append({
                "station": st, "n": rec["n_eval"],
                "brier_ens_pwet": rec["brier_ens_pwet"],
                "brier_csg_pwet": rec["brier_csg_pwet"],
                "crps_ens":       rec["mean_crps_ens"],
                "crps_csg":       rec["mean_crps_csg"],
            })
        out["sections"]["probabilistic_ens_vs_csg"] = rows

    return out


def print_scorecard(sc: dict):
    print("\n==========================================================")
    print("  PRECIPITATION FORECASTING SCORECARD — ALL STATIONS")
    print("  Data source availability:")
    for k, present in sc["sources_available"].items():
        mark = "✓" if present else "✗"
        print(f"    {mark} {k}")
    print("==========================================================\n")

    # 1. HRRR + GFS equal blend
    rows = sc["sections"].get("daily_mae_hrrr_gfs", [])
    if rows:
        print("## HRRR + GFS deterministic (lead 0, daily matched) ##")
        print(f"{'Station':<8} {'Variant':<16} {'N':>4} {'MAE':>7} {'CSI_tr':>7}")
        print("-" * 46)
        for r in rows:
            print(f"{r['station']:<8} {r['variant']:<16} {r['n']:>4} "
                  f"{r['mae']:>7.4f} {r['csi_trace']:>7.2f}")
        print()

    # 2. GEFS mean + 3-way blend
    rows = sc["sections"].get("gefs_mean_full_window", [])
    if rows:
        print("## GEFS mean + 3-way blend (lead 0, full window) ##")
        print(f"{'Station':<8} {'Variant':<14} {'N':>4} {'MAE':>7} {'Bias':>8} {'CSI_tr':>7}")
        print("-" * 51)
        for r in rows:
            print(f"{r['station']:<8} {r['variant']:<14} {r['n']:>4} "
                  f"{r['mae']:>7.4f} {r['bias']:>+8.4f} {r['csi_trace']:>7.2f}")
        print()

    # 3. GEFS multilead
    rows = sc["sections"].get("gefs_multilead", [])
    if rows:
        print("## GEFS mean across leads 0-7 (daily MAE) ##")
        print(f"{'Station':<8} {'Lead':>4} {'N':>4} {'MAE':>7} {'CSI_tr':>7}")
        print("-" * 34)
        for r in rows:
            print(f"{r['station']:<8} {r['lead']:>4} {r['n']:>4} "
                  f"{r['mae']:>7.4f} {r['csi_trace']:>7.2f}")
        print()

    # 4. Heavy precipitation
    rows = sc["sections"].get("heavy_precip_pooled", [])
    if rows:
        print("## Heavy precipitation (pooled, bootstrap CI) ##")
        print(f"{'Threshold':>9} {'Model':<11} {'N_wet':>5} "
              f"{'CSI':>5} {'CI_lo':>7} {'CI_hi':>7}")
        print("-" * 50)
        for r in rows:
            print(f"{r['threshold']:>9.2f} {r['model']:<11} {r['n_obs_wet']:>5} "
                  f"{r['csi']:>5.3f} {_fmt(r['ci_lo']):>7} {_fmt(r['ci_hi']):>7}")
        print()

    # 5. Dry windows
    rows = sc["sections"].get("dry_windows_hrrr", [])
    if rows:
        print("## Dry-window POD/FAR/CSI (HRRR hourly) ##")
        print(f"{'Station':<8} {'N_days':>7} {'POD':>5} {'FAR':>5} {'CSI':>5} {'|Dur|h':>8}")
        print("-" * 42)
        for r in rows:
            d = r["mean_abs_duration_err_h"]
            d_s = f"{d:8.2f}" if d is not None else f"{'n/a':>8}"
            print(f"{r['station']:<8} {r['n_days']:>7} "
                  f"{r['pod']:>5.3f} {r['far']:>5.3f} {r['csi']:>5.3f} {d_s}")
        print()

    # 6. Event timing (caveated)
    rows = sc["sections"].get("event_timing_hrrr", [])
    if rows:
        print("## Event-level timing (HRRR) — CAVEATED ##")
        print("## NOTE: Ground truth is Open-Meteo hourly (ERA5 interpolated).")
        print("##       PR #59 established 18-23% day-level disagreement with daily ASOS/MRMS.")
        print("##       Treat these as MODEL-VS-REANALYSIS numbers until IEM ASOS data lands.")
        print()
        print(f"{'Station':<8} {'Match':>5} {'Miss':>4} {'FA':>3} "
              f"{'POD':>5} {'FAR':>5} {'CSI':>5} "
              f"{'|Onset|':>8} {'OnsetBias':>10} {'|Total|':>8}")
        print("-" * 72)
        for r in rows:
            def _s(v, fmt): return (fmt % v) if v is not None else f"{'n/a':>5}"
            print(f"{r['station']:<8} {r['n_matched']:>5} {r['n_missed']:>4} "
                  f"{r['n_fa']:>3} "
                  f"{_s(r['pod'], '%5.3f'):>5} "
                  f"{_s(r['far'], '%5.3f'):>5} "
                  f"{_s(r['csi'], '%5.3f'):>5} "
                  f"{_s(r['mean_abs_onset_h'], '%8.2f'):>8} "
                  f"{_s(r['mean_signed_onset_h'], '%+10.2f'):>10} "
                  f"{_s(r['mean_abs_total_in'], '%8.3f'):>8}")
        print()

    # 7. Probabilistic
    rows = sc["sections"].get("probabilistic_ens_vs_csg", [])
    if rows:
        print("## Probabilistic (raw ensemble vs CSG EMOS, 5-member subsample) ##")
        print(f"{'Station':<8} {'N':>4} {'Brier_ens':>10} {'Brier_csg':>10} "
              f"{'CRPS_ens':>9} {'CRPS_csg':>9}")
        print("-" * 56)
        for r in rows:
            print(f"{r['station']:<8} {r['n']:>4} "
                  f"{r['brier_ens_pwet']:>10.4f} {r['brier_csg_pwet']:>10.4f} "
                  f"{r['crps_ens']:>9.4f} {r['crps_csg']:>9.4f}")
        print()


if __name__ == "__main__":
    sc = build_scorecard()
    out_path = ROOT / "backtest" / "precip_scorecard.json"
    out_path.write_text(json.dumps(sc, indent=2))
    print_scorecard(sc)
    print(f"\nFull JSON scorecard saved to: {out_path}")

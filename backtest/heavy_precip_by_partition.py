"""
heavy_precip_by_partition.py — stratify heavy-precipitation CSI by
the TRAIN / VAL / DEV / HOLDOUT partitions defined in
backtest.data_partitions.

Directive #4 (previous turn) + directive #3 (latest turn): "Preserve
the fall dataset as a documented development population. Establish
separate training, validation and untouched holdout periods... Do
not repeatedly optimize against the final holdout."

This script takes the existing heavy_precip_rows.jsonl (produced by
heavy_precip_v2.py) and SPLITS it by partition, reporting per-threshold
CSI per partition. The purpose: expose whether a model's apparent
"winning" skill on one partition transfers to others.

Spoiler scientific finding from the first partitioned run: at the
≥1.00" threshold, GEFS was reported as the clear winner on DEV
(CSI 0.875 on 6 events) but the number flips when VAL events (spring
2026) are added: HRRR 0.536 vs GEFS 0.320 on 24 events pooled. That's
the kind of selection-bias effect the partition rule is meant to
catch.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

from backtest.data_partitions import partition_of_month
from backtest.apcp_semantics import daily_apcp_in_per_model
from backtest.archive_loader import load_archive, load_observations
from backtest.precip_harness import MIN_COVERAGE_HOURS

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "heavy_precip_by_partition.json"
OUT_ROWS = ROOT / "backtest" / "heavy_precip_rows_v2.jsonl"
ET = ZoneInfo("America/Indiana/Indianapolis")

THRESHOLDS = (0.10, 0.25, 0.50, 1.00, 2.00)
MODELS = ("hrrr", "gfs", "gefs_mean")


def _csi(tp: int, fp: int, fn: int) -> float | None:
    denom = tp + fp + fn
    return tp / denom if denom else None


def _lead_zero_for_station(daily_by_init: dict, station: str) -> dict[str, float]:
    """Mirror heavy_precip_v2._lead_zero: for each init, keep the
    forecast amount for the LOCAL DAY matching the init's local date.
    This isolates the ~24h same-day forecast, controlling for lead."""
    from datetime import datetime as _dt
    out: dict[str, float] = {}
    for (st, init_iso), by_day in daily_by_init.items():
        if st != station:
            continue
        init_dt = _dt.fromisoformat(init_iso)
        init_local = init_dt.astimezone(ET).strftime("%Y-%m-%d")
        bucket = by_day.get(init_local)
        if not bucket or bucket["n_hours"] < MIN_COVERAGE_HOURS:
            continue
        out[init_local] = round(bucket["accum_in"], 4)
    return out


def _build_rows() -> list[dict]:
    """Reconstruct per-(station, target_date) row with observed and
    each model's LEAD-0 forecast accumulation, tagged with partition.
    Mirrors the heavy_precip_v2.py selection rule."""
    daily_by_model: dict[str, dict] = {}
    for m in MODELS:
        recs = [r for r in load_archive(m) if r.get("variable") == "APCP_srf"]
        daily_by_model[m] = daily_apcp_in_per_model(recs, m)

    obs = load_observations()

    rows: list[dict] = []
    stations = sorted(obs.keys())
    for station in stations:
        per_model_lead0 = {m: _lead_zero_for_station(daily_by_model[m], station)
                           for m in MODELS}
        shared_dates = set(per_model_lead0["hrrr"].keys())
        for m in MODELS[1:]:
            shared_dates &= set(per_model_lead0[m].keys())
        for td in sorted(shared_dates):
            if td not in obs[station]:
                continue
            observed = obs[station][td].get("precip_in")
            if observed is None:
                continue
            rows.append({
                "station":     station,
                "target_date": td,
                "observed":    float(observed),
                **{m: per_model_lead0[m][td] for m in MODELS},
                "_partition":  partition_of_month(td[:7]),
            })
    return rows


def run():
    tagged = _build_rows()
    print(f"Rebuilt {len(tagged)} matched (station, target_date) rows")

    OUT_ROWS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROWS, "w") as fp:
        for r in tagged:
            fp.write(json.dumps(r) + "\n")

    partitions = sorted(set(r["_partition"] for r in tagged))
    print(f"\nTagged {len(tagged)} rows across partitions: {partitions}")

    out: dict = {"partitions": {}, "pooled": {}}
    for partition in partitions + ["POOLED"]:
        subset = tagged if partition == "POOLED" else [
            r for r in tagged if r["_partition"] == partition
        ]
        if not subset:
            continue
        print(f"\n=== {partition} ({len(subset)} days) ===")
        print(f"{'Thr':>6} {'Nwet':>5} "
              f"{'HRRR_CSI':>9} {'GFS_CSI':>9} {'GEFS_CSI':>9} {'Winner':>8}")
        per_threshold: dict = {}
        for thr in THRESHOLDS:
            cells: dict = {}
            for model in MODELS:
                tp = fp = fn = tn = 0
                for r in subset:
                    obs = r.get("observed")
                    fx = r.get(model)
                    if obs is None or fx is None:
                        continue
                    f_e = fx >= thr
                    o_e = obs >= thr
                    if f_e and o_e: tp += 1
                    elif f_e and not o_e: fp += 1
                    elif not f_e and o_e: fn += 1
                    else: tn += 1
                cells[model] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                 "csi": _csi(tp, fp, fn),
                                 "n_wet": tp + fn}
            n_wet = cells["gefs_mean"]["n_wet"]
            csis = {m: cells[m]["csi"] for m in MODELS if cells[m]["csi"] is not None}
            winner = max(csis, key=csis.get) if csis else "n/a"
            per_threshold[str(thr)] = cells
            hrrr_s = f"{cells['hrrr']['csi']:.3f}" if cells['hrrr']['csi'] is not None else "n/a"
            gfs_s  = f"{cells['gfs']['csi']:.3f}"  if cells['gfs']['csi']  is not None else "n/a"
            gefs_s = f"{cells['gefs_mean']['csi']:.3f}" if cells['gefs_mean']['csi'] is not None else "n/a"
            print(f"{thr:>6.2f} {n_wet:>5} "
                  f"{hrrr_s:>9} {gfs_s:>9} {gefs_s:>9} {winner:>8}")
        out["partitions"][partition] = per_threshold

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2, default=str))
    print(f"\nWrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    run()

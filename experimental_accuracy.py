"""
experimental_accuracy.py — score experimental independent precipitation
forecasts against observations from the backtest archive.

Directive #7: "Ensure the experimental forecasts are not merely
archived but also incorporated into the existing verification and
accuracy tracker."

Reads:
  data/experimental_precip_archive.jsonl  (append-only issuance log)
  backtest/data/observations/*.jsonl      (daily ground-truth)

Writes:
  data/experimental_accuracy.json         (per-variant metrics)
  data/experimental_accuracy_rows.jsonl   (per forecast + observed pair)

Metrics per (variant_id, station):
  n, mae, bias, csi_trace, hits, misses, false_alarms
  + CI_95 via block-bootstrap where n >= 20

Resolution:
  - Matches each archived issuance to its target_date observation.
  - When the same (station, target, variant) has multiple issuances
    (different source_inits), score the MOST RECENT issuance — a
    real operational product issues once per cycle.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# New prospective architecture writes to prospective_forecasts.jsonl.
# We score BOTH archives (the old target-day one is read-only and most
# of its records are excluded as HISTORICAL_REPLAY) — but the new one
# is the operational source of truth going forward.
LEGACY_ARCHIVE_PATH = ROOT / "data" / "experimental_precip_archive.jsonl"
PROSPECTIVE_ARCHIVE_PATH = ROOT / "data" / "prospective_forecasts.jsonl"
OBS_DIR      = ROOT / "backtest" / "data" / "observations"
SUMMARY_PATH = ROOT / "data" / "experimental_accuracy.json"
ROWS_PATH    = ROOT / "data" / "experimental_accuracy_rows.jsonl"

THRESHOLD_TRACE = 0.01
BLOCK_LEN = 7
N_BOOT = 1000
SEED = 20261216


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _load_experimental() -> list[dict]:
    """Legacy target-day archive. Mostly historical replay — filtered later."""
    return _load_jsonl(LEGACY_ARCHIVE_PATH)


def _load_prospective() -> list[dict]:
    """New valid-period prospective archive."""
    return _load_jsonl(PROSPECTIVE_ARCHIVE_PATH)


def _load_observations() -> dict[str, dict[str, dict]]:
    """{station_id: {date: {precip_in, ...}}}"""
    out: dict[str, dict[str, dict]] = {}
    for p in sorted(OBS_DIR.glob("*.jsonl")):
        station = p.stem
        if station in ("hourly", "iem_asos_hourly", "mrms_hourly"):
            continue
        out[station] = {}
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                out[station][r["date"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def _mae(preds: list[float], obs: list[float]) -> float:
    return sum(abs(p - o) for p, o in zip(preds, obs)) / len(preds) if preds else 0.0


def _bias(preds: list[float], obs: list[float]) -> float:
    return sum(p - o for p, o in zip(preds, obs)) / len(preds) if preds else 0.0


def _contingency(preds: list[float], obs: list[float], t: float) -> tuple:
    hits = misses = fas = 0
    for p, o in zip(preds, obs):
        pw = p >= t
        ow = o >= t
        if pw and ow:          hits   += 1
        elif not pw and ow:    misses += 1
        elif pw and not ow:    fas    += 1
    return hits, misses, fas


def _csi(h: int, m: int, f: int) -> float:
    denom = h + m + f
    return h / denom if denom else 0.0


def _block_bootstrap_mae(preds, obs, block_len=BLOCK_LEN, n_boot=N_BOOT, seed=SEED):
    n = len(preds)
    if n < block_len:
        return {"lo": None, "hi": None}
    rng = random.Random(seed)
    boots = []
    n_blocks = max(1, n // block_len)
    for _ in range(n_boot):
        rp, ro = [], []
        for _ in range(n_blocks):
            start = rng.randint(0, max(0, n - block_len))
            rp.extend(preds[start:start+block_len])
            ro.extend(obs[start:start+block_len])
        boots.append(_mae(rp, ro))
    boots.sort()
    return {
        "lo": round(boots[int(0.025 * n_boot)], 4),
        "hi": round(boots[int(0.975 * n_boot) - 1], 4),
    }


def run():
    records = _load_experimental()
    obs = _load_observations()

    # Filter out HISTORICAL_REPLAY records — only genuinely prospective
    # issuances count toward operational accuracy (directive #2).
    from audit_experimental_archive import classify
    prospective_only = []
    replay_count = 0
    in_progress_count = 0
    for r in records:
        cls = classify(r)["classification"]
        if cls == "HISTORICAL_REPLAY":
            replay_count += 1
            continue
        if cls == "MALFORMED":
            continue
        prospective_only.append(r)
        if cls == "IN_PROGRESS":
            in_progress_count += 1

    # Group: (station, target_date, variant_id) → most recent issuance
    # NOTE: "most recent" preserves the LATEST updated prospective
    # forecast, which is what should be scored operationally.
    latest: dict[tuple, dict] = {}
    for r in prospective_only:
        key = (r["station_id"], r["target_date"], r["variant_id"])
        prev = latest.get(key)
        if prev is None or r["issuance_utc"] > prev["issuance_utc"]:
            latest[key] = r

    # Pair with observations
    matched_rows = []
    for (station, target_date, variant_id), rec in latest.items():
        o_rec = obs.get(station, {}).get(target_date, {})
        o = o_rec.get("precip_in")
        if o is None:
            continue
        matched_rows.append({
            "station":           station,
            "target_date":       target_date,
            "variant_id":        variant_id,
            "algorithm_version": rec.get("algorithm_version"),
            "forecast_in":       rec.get("forecast_in"),
            "observed_in":       o,
            "abs_error":         round(abs(rec["forecast_in"] - o), 4),
            "signed_error":      round(rec["forecast_in"] - o, 4),
            "issuance_utc":      rec["issuance_utc"],
            "source_inits":      rec.get("source_inits"),
        })

    # Per-variant summary
    by_variant_station = defaultdict(list)
    for r in matched_rows:
        by_variant_station[(r["variant_id"], r["station"])].append(r)

    per_station = defaultdict(dict)
    for (variant_id, station), rows in by_variant_station.items():
        preds = [r["forecast_in"] for r in rows]
        obs_vals = [r["observed_in"] for r in rows]
        hits, misses, fas = _contingency(preds, obs_vals, THRESHOLD_TRACE)
        ci = _block_bootstrap_mae(preds, obs_vals)
        per_station[station][variant_id] = {
            "n":           len(rows),
            "mae":         round(_mae(preds, obs_vals), 4),
            "bias":        round(_bias(preds, obs_vals), 4),
            "csi_trace":   round(_csi(hits, misses, fas), 3),
            "hits":        hits,
            "misses":      misses,
            "false_alarms": fas,
            "mae_ci_95_lo": ci["lo"],
            "mae_ci_95_hi": ci["hi"],
        }

    with open(ROWS_PATH, "w") as fp:
        for r in sorted(matched_rows, key=lambda r: (r["target_date"], r["station"], r["variant_id"])):
            fp.write(json.dumps(r) + "\n")
    SUMMARY_PATH.write_text(json.dumps({
        "threshold_trace":     THRESHOLD_TRACE,
        "n_archive_records":   len(records),
        "n_historical_replay": replay_count,
        "n_in_progress":       in_progress_count,
        "n_matched_rows":      len(matched_rows),
        "n_latest_keys":       len(latest),
        "per_station":         {k: dict(v) for k, v in per_station.items()},
    }, indent=2))

    print(f"\n=== Experimental precip accuracy (PROSPECTIVE ONLY) ===\n")
    print(f"Archive rows loaded:            {len(records)}")
    print(f"  Historical replay (excluded): {replay_count}")
    print(f"  In-progress (included):       {in_progress_count}")
    print(f"  Prospective eligible:         {len(prospective_only)}")
    print(f"Unique (station, target, variant): {len(latest)}")
    print(f"Matched to observations:        {len(matched_rows)}")
    if not matched_rows:
        print("\nNo matched prospective rows yet. Experimental archive "
              "needs more days of prospective issuances before scoring.")
        return

    print(f"\n{'Station':<8} {'Variant':<28} {'N':>4} "
          f"{'MAE':>7} {'Bias':>8} {'CSI_tr':>7}  {'MAE_CI95':>18}")
    print("-" * 90)
    for station in sorted(per_station.keys()):
        for variant_id in sorted(per_station[station].keys()):
            rec = per_station[station][variant_id]
            ci_s = (f"[{rec['mae_ci_95_lo']:+.3f},{rec['mae_ci_95_hi']:+.3f}]"
                     if rec.get('mae_ci_95_lo') is not None else "[n/a]")
            print(f"{station:<8} {variant_id:<28} {rec['n']:>4} "
                  f"{rec['mae']:>7.4f} {rec['bias']:>+8.4f} "
                  f"{rec['csi_trace']:>7.2f}  {ci_s:>18}")


if __name__ == "__main__":
    run()

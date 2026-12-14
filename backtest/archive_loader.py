"""
archive_loader.py — turn compact-JSONL archive records into
daily-forecast rows the backtest harness understands.

The forecast_engine.py / backtest/harness.py pipeline is built around
rows shaped like:

    {logged_date, target_date, lead_days, source, high, low,
     precip_amount, precip_prob, cloud_cover, ...}

Our archive stores hourly samples keyed on
`(station_id, model, init_datetime, fxx, variable, value)`.

This module bridges the two. For each (station_id, model, init_date)
with ≥ ~24 hourly samples that fall inside a local-ET calendar day,
emit one daily row per target_date:

    {
      station_id:    FTCY,
      logged_date:   2026-12-05,   # init date in local ET
      target_date:   2026-12-06,   # the local-ET calendar day we aggregate over
      lead_days:     1,            # target_date - logged_date
      source:        "hrrr_archive",   # distinct from live "hrrr" source
      high:          62.0,         # max of hourly TMP_2m within that local day (°F)
      low:           48.0,         # min (°F)
      precip_amount: null,         # requires APCP cumulative-diff; follow-up
      precip_prob:   null,         # deterministic
      cloud_cover:   null,         # tcdc not yet in pilot vars
      ...
    }

Keeps the model identifier distinct (`hrrr_archive` not `hrrr`) so
rows produced from the archive never contaminate the live-data skill
table, and matched-sample comparisons can be made strictly between
live-vs-live or archive-vs-archive.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "backtest" / "data"
ET = ZoneInfo("America/Indiana/Indianapolis")


def _k_to_f(k: float) -> float:
    return k * 9.0 / 5.0 - 459.67


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def load_archive(model: str) -> list[dict]:
    """Read every monthly JSONL for a model and return the deduped records."""
    model_dir = DATA_ROOT / model
    if not model_dir.exists():
        return []
    keyed: dict[tuple, dict] = {}
    for p in sorted(model_dir.glob("*.jsonl")):
        for r in _load_jsonl(p):
            k = (
                r.get("station_id"), r.get("model"),
                r.get("init_datetime"), r.get("fxx"), r.get("variable"),
            )
            if None in k:
                continue
            keyed[k] = r
    return list(keyed.values())


def daily_rows_from_archive(records: list[dict], model_name: str = None) -> list[dict]:
    """
    Group archive records by (station, init), aggregate hourly TMP_2m to
    per-local-ET-day min and max, emit one daily row per target_date.

    Precipitation amount / probability require either APCP cumulative-
    diff (HRRR) or further processing; left as None here and deferred.
    Cloud cover uses mean of TCDC_atm if present.

    model_name: override the "source" field in output rows. Defaults to
    `<original_model>_archive` to keep archive-derived rows namespaced
    separately from live rows in any downstream mixing.
    """
    # Group by (station, init)
    groups = defaultdict(list)
    for r in records:
        groups[(r["station_id"], r["model"], r["init_datetime"])].append(r)

    out = []
    for (station, model, init_iso), rs in groups.items():
        # Index per variable → {fxx: value}
        by_var: dict[str, dict[int, float]] = defaultdict(dict)
        for r in rs:
            by_var[r["variable"]][r["fxx"]] = r["value"]
        tmp_by_fxx  = by_var.get("TMP_2m", {})
        tcdc_by_fxx = by_var.get("TCDC_atm", {})
        if not tmp_by_fxx:
            continue

        # For each fxx we know the valid_time (init + fxx hours UTC).
        init_dt = datetime.fromisoformat(init_iso)
        by_local_day_temps = defaultdict(list)
        by_local_day_clouds = defaultdict(list)
        for fxx, kelvin in tmp_by_fxx.items():
            valid_utc = init_dt.replace() + __import__("datetime").timedelta(hours=fxx)
            local = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
            by_local_day_temps[local].append(kelvin)
            if fxx in tcdc_by_fxx:
                by_local_day_clouds[local].append(tcdc_by_fxx[fxx])

        logged_date = init_dt.astimezone(ET).strftime("%Y-%m-%d")

        for local_day, kelvins in sorted(by_local_day_temps.items()):
            if len(kelvins) < 6:
                # Require at least 6 hours within the day to call it a
                # real daily min/max.  (A corner run at the edge of the
                # fxx window would otherwise emit a spuriously narrow
                # min/max.)
                continue
            fahr = [_k_to_f(k) for k in kelvins]
            cloud_vals = by_local_day_clouds.get(local_day, [])
            row = {
                "station_id":   station,
                "source":       model_name or f"{model}_archive",
                "logged_date":  logged_date,
                "target_date":  local_day,
                "lead_days":    (datetime.fromisoformat(local_day).date()
                                  - datetime.fromisoformat(logged_date).date()).days,
                "high":         round(max(fahr)),
                "low":          round(min(fahr)),
                "cloud_cover":  (round(sum(cloud_vals) / len(cloud_vals))
                                 if cloud_vals else None),
                "precip_prob":    None,   # deterministic model
                "precip_amount":  None,   # APCP aggregation deferred
                "n_hours":        len(kelvins),
            }
            out.append(row)
    return out


def load_observations() -> dict[str, dict]:
    """
    Return {station_id: {date: obs_record}} from backtest/data/observations/*.jsonl.
    """
    obs_root = DATA_ROOT / "observations"
    out: dict[str, dict] = defaultdict(dict)
    if not obs_root.exists():
        return out
    for p in sorted(obs_root.glob("*.jsonl")):
        for r in _load_jsonl(p):
            sid = r.get("station_id")
            d   = r.get("date")
            if sid and d:
                out[sid][d] = r
    return out


if __name__ == "__main__":
    # Quick diagnostic dump: what's in the archive and what observations
    # match? Useful during acquisition to track coverage.
    records = load_archive("hrrr")
    print(f"HRRR archive records: {len(records)}")
    rows = daily_rows_from_archive(records)
    print(f"Daily rows emitted:   {len(rows)}")
    stations = sorted(set(r["station_id"] for r in rows))
    print(f"Stations present:     {stations}")

    obs = load_observations()
    for sid in stations:
        n_obs = len(obs.get(sid, {}))
        print(f"  {sid}: {n_obs} daily observations persisted")

    # Peek at the first few rows
    print(f"\nSample daily rows:")
    for r in rows[:5]:
        print(f"  {r['station_id']:<6} {r['logged_date']}→{r['target_date']} "
              f"lead={r['lead_days']}  high={r['high']}°F  low={r['low']}°F  "
              f"(n_hours={r['n_hours']})")

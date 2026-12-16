"""
coverage_audit.py — produce a concrete audit of what's actually
acquired, as opposed to what workflows reported "success" on.

Directive #7: "Verify actual data completeness rather than relying
on workflow success."

For each (model, year, month, station, variable), this computes:
  - cycles_with_data: number of distinct init_datetime values
  - expected_cycles: 30 or 31 per month (for 06Z-only acquisition)
  - coverage_pct: how much of a month actually landed
  - fxx_min, fxx_max: lead-time range per model
  - station_coverage: whether each of the 4 ASOS stations is present

Also audits the IEM observations: are all 13 months present per
station with ≥95% day coverage?

Output: backtest/coverage_audit.json + a human-readable summary.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "backtest" / "coverage_audit.json"

STATIONS = ("CMH", "DAY", "IND", "SPI", "FTCY")
IEM_STATIONS = ("CMH", "DAY", "IND", "SPI")   # FTCY has no ASOS


def _days_in_month(y: int, m: int) -> int:
    from calendar import monthrange
    return monthrange(y, m)[1]


def audit_forecast_model(model: str) -> dict:
    d = ROOT / "backtest" / "data" / model
    if not d.exists():
        return {"present": False}
    months = {}
    for f in sorted(d.glob("*.jsonl")):
        if f.stem.startswith("_"):
            continue
        ym = f.stem
        try:
            y, m = int(ym[:4]), int(ym[5:7])
        except ValueError:
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        inits = set()
        variables = set()
        stations = set()
        fxx_vals = []
        for r in rows:
            if r.get("init_datetime"):
                inits.add(r["init_datetime"])
            if r.get("variable"):
                variables.add(r["variable"])
            if r.get("station_id"):
                stations.add(r["station_id"])
            if r.get("fxx") is not None:
                fxx_vals.append(r["fxx"])
        days_expected = _days_in_month(y, m)
        months[ym] = {
            "n_rows":          len(rows),
            "cycles_present":  len(inits),
            "cycles_expected": days_expected,   # one per day at 06Z
            "coverage_pct":    round(100 * len(inits) / days_expected, 1),
            "variables":       sorted(variables),
            "stations":        sorted(stations),
            "fxx_range":       [min(fxx_vals), max(fxx_vals)] if fxx_vals else None,
            "complete_stations": sorted(stations) == sorted(STATIONS),
        }
    return {"present": True, "months": months}


def audit_iem_hourly(station_id: str) -> dict:
    p = ROOT / "backtest" / "data" / "observations" / "iem_asos_hourly" / f"{station_id}.jsonl"
    if not p.exists():
        return {"present": False}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    by_month = defaultdict(int)
    for r in rows:
        v = r.get("valid_utc")
        if v:
            by_month[v[:7]] += 1
    month_summary = {}
    for ym, n in sorted(by_month.items()):
        y, m = int(ym[:4]), int(ym[5:7])
        hours_expected = _days_in_month(y, m) * 24
        month_summary[ym] = {
            "n_hours":          n,
            "hours_expected":   hours_expected,
            "coverage_pct":     round(100 * n / hours_expected, 1),
        }
    return {"present": True, "months": month_summary, "total_hours": len(rows)}


def audit_iem_daily(station_id: str) -> dict:
    p = ROOT / "backtest" / "data" / "observations" / f"{station_id}.jsonl"
    if not p.exists():
        return {"present": False}
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    by_month = defaultdict(int)
    snow_by_month = defaultdict(int)
    for r in rows:
        d = r.get("date")
        if d:
            by_month[d[:7]] += 1
            if r.get("snow_in") is not None:
                snow_by_month[d[:7]] += 1
    month_summary = {}
    for ym, n in sorted(by_month.items()):
        y, m = int(ym[:4]), int(ym[5:7])
        days_expected = _days_in_month(y, m)
        month_summary[ym] = {
            "n_days":              n,
            "days_expected":       days_expected,
            "coverage_pct":        round(100 * n / days_expected, 1),
            "days_with_snow_col":  snow_by_month[ym],
        }
    return {"present": True, "months": month_summary, "total_days": len(rows)}


def main():
    audit: dict = {"models": {}, "observations": {"iem_hourly": {}, "iem_daily": {}}}
    for m in ("hrrr", "gfs", "nbm", "gefs_mean"):
        audit["models"][m] = audit_forecast_model(m)
    # GEFS members — show which are present
    gefs_members = []
    data_root = ROOT / "backtest" / "data"
    for d in sorted(data_root.iterdir() if data_root.exists() else []):
        if d.name.startswith("gefs_gep") or d.name.startswith("gefs_gec"):
            # count how many months of data
            months_count = len([f for f in d.glob("*.jsonl") if not f.stem.startswith("_")])
            gefs_members.append({"member": d.name, "months": months_count})
    audit["models"]["gefs_members"] = gefs_members
    audit["models"]["n_gefs_members_present"] = len(gefs_members)
    audit["models"]["n_gefs_members_expected"] = 31

    for s in IEM_STATIONS:
        audit["observations"]["iem_hourly"][s] = audit_iem_hourly(s)
        audit["observations"]["iem_daily"][s] = audit_iem_daily(s)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(audit, indent=2))
    print(f"Wrote {OUT_JSON.relative_to(ROOT)}\n")

    # Human summary
    print("=" * 70)
    print(f"FORECAST ARCHIVES")
    print("=" * 70)
    for m in ("hrrr", "gfs", "nbm", "gefs_mean"):
        a = audit["models"][m]
        if not a.get("present"):
            print(f"  {m}: NOT PRESENT")
            continue
        print(f"\n  {m}:")
        for ym, info in sorted(a["months"].items()):
            flag = "✓" if info["complete_stations"] else "⚠"
            print(f"    {flag} {ym}: {info['cycles_present']}/{info['cycles_expected']} cycles "
                  f"({info['coverage_pct']}%), "
                  f"fxx {info['fxx_range']}, "
                  f"vars={len(info['variables'])}")
    print()
    print(f"  GEFS members: {audit['models']['n_gefs_members_present']}/{audit['models']['n_gefs_members_expected']}")
    members_present = sorted(m["member"] for m in gefs_members)
    expected = {f"gefs_gec00"} | {f"gefs_gep{i:02d}" for i in range(1, 31)}
    missing = sorted(expected - set(members_present))
    if missing:
        print(f"    MISSING: {missing}")

    print()
    print("=" * 70)
    print(f"IEM HOURLY OBSERVATIONS")
    print("=" * 70)
    for s in IEM_STATIONS:
        a = audit["observations"]["iem_hourly"][s]
        if not a.get("present"):
            print(f"  {s}: NOT PRESENT")
            continue
        incomplete_months = [
            ym for ym, info in a["months"].items()
            if info["coverage_pct"] < 95.0
        ]
        total_months = len(a["months"])
        print(f"  {s}: {a['total_hours']} hours across {total_months} months, "
              f"incomplete months: {incomplete_months or 'none'}")
    print()
    print("=" * 70)
    print(f"IEM DAILY OBSERVATIONS")
    print("=" * 70)
    for s in IEM_STATIONS:
        a = audit["observations"]["iem_daily"][s]
        if not a.get("present"):
            print(f"  {s}: NOT PRESENT")
            continue
        snow_total = sum(m["days_with_snow_col"] for m in a["months"].values())
        total_days = a["total_days"]
        print(f"  {s}: {total_days} days, {snow_total} with snow_in column")


if __name__ == "__main__":
    main()

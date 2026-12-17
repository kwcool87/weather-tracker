"""
data_coverage.py — report precipitation data coverage across the
entire backtest archive.

Directive #5: "Report available coverage by model, station, variable,
forecast initialization, forecast lead and calendar period."

Walks every backtest/data/{model}/*.jsonl file and backtest/data/
observations/* and reports:
  - per (model, station, variable, month): record count, unique inits,
    unique target days
  - per (station, variable, month) for observations
  - per (station, month) for IEM ASOS hourly and Open-Meteo hourly

Produces a compact JSON summary at backtest/data_coverage.json and
a text table for the operator.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "backtest" / "data"
OBS_ROOT = DATA_ROOT / "observations"
SUMMARY_PATH = ROOT / "backtest" / "data_coverage.json"


def _month_of(iso: str) -> str:
    """YYYY-MM from an ISO or YYYY-MM-DD string."""
    return iso[:7] if iso and len(iso) >= 7 else "unknown"


def coverage_models() -> dict:
    """Per-(model, month, variable) coverage from forecast archives."""
    out: dict = {}
    for model_dir in sorted(DATA_ROOT.iterdir()):
        if not model_dir.is_dir() or model_dir.name == "observations":
            continue
        model = model_dir.name
        per_month: dict = defaultdict(lambda: {
            "records":    0,
            "stations":   set(),
            "variables":  set(),
            "inits":      set(),
        })
        for fp in sorted(model_dir.glob("*.jsonl")):
            for line in fp.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                m = _month_of(r.get("init_datetime", ""))
                per_month[m]["records"] += 1
                per_month[m]["stations"].add(r.get("station_id"))
                per_month[m]["variables"].add(r.get("variable"))
                per_month[m]["inits"].add(r.get("init_datetime"))
        out[model] = {
            m: {
                "records":     rec["records"],
                "stations":    sorted(s for s in rec["stations"] if s),
                "variables":   sorted(v for v in rec["variables"] if v),
                "n_inits":     len(rec["inits"]),
                "first_init":  min((i for i in rec["inits"] if i), default=None),
                "last_init":   max((i for i in rec["inits"] if i), default=None),
            }
            for m, rec in per_month.items()
        }
    return out


def coverage_observations_daily() -> dict:
    """Daily IEM observations."""
    out: dict = {}
    for fp in sorted(OBS_ROOT.glob("*.jsonl")):
        station = fp.stem
        per_month: dict = defaultdict(int)
        for line in fp.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            date = r.get("date")
            if not date:
                continue
            per_month[_month_of(date)] += 1
        if per_month:
            out[station] = dict(per_month)
    return out


def coverage_observations_subdir(subdir: str) -> dict:
    """Hourly observations under backtest/data/observations/<subdir>/*.jsonl."""
    out: dict = {}
    d = OBS_ROOT / subdir
    if not d.exists():
        return out
    for fp in sorted(d.glob("*.jsonl")):
        station = fp.stem
        per_month: dict = defaultdict(int)
        for line in fp.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # Hourly records may have valid_utc (IEM) or date+hourly (Open-Meteo)
            iso = r.get("valid_utc") or r.get("hour_utc") or r.get("date")
            if not iso:
                continue
            per_month[_month_of(iso)] += 1
        if per_month:
            out[station] = dict(per_month)
    return out


PRECIP_REQUIRED_VARIABLE = "APCP_srf"
PRIMARY_MODELS = ("hrrr", "gfs", "gefs_mean")
EXPECTED_STATIONS = ("CMH", "DAY", "FTCY", "IND", "SPI")
MIN_IEM_HOURS_PER_MONTH = 600  # ≥ 25 days of ≥ 20 h/day


def identify_gaps(models: dict, iem_hourly: dict, om_hourly: dict,
                    mrms_hourly: dict) -> dict:
    """Compare acquired coverage to what verification needs.

    Flags (directive #5: "Verify that successful acquisition workflows
    actually deliver complete, usable datasets. Report available
    coverage by model, station, variable, forecast initialization,
    forecast lead and calendar period.")
    """
    gaps: dict = {
        "precip_variable_missing_by_month": {},
        "stations_missing_by_model_month":  {},
        "iem_month_sparse":                 {},
        "mrms_coverage":                    "none" if not mrms_hourly else "partial",
        "notes":                            [],
    }

    # 1) Which months are missing APCP_srf for a primary model?
    for model in PRIMARY_MODELS:
        model_data = models.get(model, {})
        for month, info in sorted(model_data.items()):
            vars_ = set(info.get("variables", []))
            if PRECIP_REQUIRED_VARIABLE not in vars_:
                gaps["precip_variable_missing_by_month"].setdefault(model, []).append(month)

    # 2) Which (model, month) is missing a station?
    for model in PRIMARY_MODELS:
        model_data = models.get(model, {})
        for month, info in sorted(model_data.items()):
            stations_ = set(info.get("stations", []))
            missing = [s for s in EXPECTED_STATIONS if s not in stations_]
            if missing:
                gaps["stations_missing_by_model_month"].setdefault(model, {})[month] = missing

    # 3) Sparse IEM hourly months
    for station, months in iem_hourly.items():
        for month, n in months.items():
            if n < MIN_IEM_HOURS_PER_MONTH:
                gaps["iem_month_sparse"].setdefault(station, []).append(
                    {"month": month, "hours": n,
                      "expected_min": MIN_IEM_HOURS_PER_MONTH})

    # 4) MRMS: directive calls out radar nowcasting dependency
    if not mrms_hourly:
        gaps["notes"].append(
            "MRMS hourly archive is EMPTY. Radar nowcasting (directive #4) "
            "requires MRMS or NEXRAD acquisition; otherwise the existing "
            "pysteps module runs only on reused forecasts rather than radar.")
    # 5) GEFS member coverage
    gefs_members = sorted(k for k in models.keys()
                            if k.startswith("gefs_") and k != "gefs_mean")
    gaps["gefs_members_present"] = gefs_members
    if len(gefs_members) < 31:
        gaps["notes"].append(
            f"GEFS ensemble has {len(gefs_members)} members (expect 31). "
            "Directive #5: continue full 31-member GEFS acquisition.")
    return gaps


def run():
    models = coverage_models()
    obs_daily = coverage_observations_daily()
    iem_hourly = coverage_observations_subdir("iem_asos_hourly")
    om_hourly = coverage_observations_subdir("hourly")
    mrms_hourly = coverage_observations_subdir("mrms_hourly")
    gaps = identify_gaps(models, iem_hourly, om_hourly, mrms_hourly)

    summary = {
        "models":        models,
        "obs_daily":     obs_daily,
        "iem_hourly":    iem_hourly,
        "openmeteo_hourly":  om_hourly,
        "mrms_hourly":   mrms_hourly,
        "gaps":          gaps,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=list))

    print("\n=== Data Coverage Report ===\n")
    print(f"{'Model':<14} {'Month':<9} {'Records':>8} {'Inits':>5} "
          f"{'Stations':<30} {'Variables':<60}")
    print("-" * 125)
    for model in sorted(models.keys()):
        for m in sorted(models[model].keys()):
            rec = models[model][m]
            print(f"{model:<14} {m:<9} {rec['records']:>8} {rec['n_inits']:>5} "
                  f"{','.join(rec['stations'])[:30]:<30} "
                  f"{','.join(rec['variables'])[:60]:<60}")

    print(f"\nDaily observations (per station per month):")
    for station in sorted(obs_daily.keys()):
        months = obs_daily[station]
        s = ", ".join(f"{m}={n}" for m, n in sorted(months.items()))
        print(f"  {station}: {s}")

    print(f"\nIEM ASOS hourly (per station per month):")
    for station in sorted(iem_hourly.keys()):
        months = iem_hourly[station]
        s = ", ".join(f"{m}={n}" for m, n in sorted(months.items()))
        print(f"  {station}: {s}")

    print(f"\nOpen-Meteo hourly (per station per month):")
    for station in sorted(om_hourly.keys()):
        months = om_hourly[station]
        s = ", ".join(f"{m}={n}" for m, n in sorted(months.items()))
        print(f"  {station}: {s}")

    print(f"\nMRMS hourly (per station per month):")
    if mrms_hourly:
        for station in sorted(mrms_hourly.keys()):
            months = mrms_hourly[station]
            s = ", ".join(f"{m}={n}" for m, n in sorted(months.items()))
            print(f"  {station}: {s}")
    else:
        print("  (none)")

    print("\n=== GAPS ===")
    if gaps["precip_variable_missing_by_month"]:
        print("Precip variable (APCP_srf) MISSING for primary model/month:")
        for model, months in gaps["precip_variable_missing_by_month"].items():
            print(f"  {model}: {', '.join(months)}")
    else:
        print("Primary models have APCP_srf in every covered month.")

    if gaps["stations_missing_by_model_month"]:
        print("\nStations missing from (model, month):")
        for model, months in gaps["stations_missing_by_model_month"].items():
            for month, missing in months.items():
                print(f"  {model} {month}: missing {missing}")
    else:
        print("All primary (model, month) have all expected stations.")

    if gaps["iem_month_sparse"]:
        print(f"\nIEM hourly months below {MIN_IEM_HOURS_PER_MONTH}h:")
        for station, items in gaps["iem_month_sparse"].items():
            summary = ", ".join(f"{i['month']}={i['hours']}h" for i in items)
            print(f"  {station}: {summary}")

    print(f"\nGEFS members present ({len(gaps['gefs_members_present'])}/31): "
           f"{', '.join(gaps['gefs_members_present'][:5])}...")
    if gaps["notes"]:
        print("\nNotes:")
        for n in gaps["notes"]:
            print(f"  - {n}")


if __name__ == "__main__":
    run()

"""
custom_forecast.py — blended daily forecast.

For each lead day we pick the best measured source for each variable,
based on the 65-day fair accuracy comparison (Sep 30 – Dec 5 2026, see
data/). Then we also report how much the full set of sources disagree,
so the UI can show a confidence band.

Grounded choices:
  - Highs: ICON (best high MAE at every lead), fallback NWS/ECMWF/GFS
  - Lows:  GFS short-range, NWS/ECMWF later
  - Precip amount: HRRR 0-2d, ICON 3-5d, GFS 6-7d
  - Precip prob:   NWS 0-6d (best Brier/Hit%), ECMWF for 7+
  - Cloud cover:   ICON (no direct skill test; ties to high-temp accuracy)

Reads the most recent logged_date in data/forecasts.json and writes
data/custom_forecast.json plus prints a human-readable table.
"""
import json
from collections import defaultdict
from pathlib import Path

LABEL = {
    "nws":      "NWS",
    "om_gfs":   "GFS",
    "om_ecmwf": "ECMWF",
    "om_icon":  "ICON",
    "hrrr":     "HRRR",
    "bam":      "BAM",
}

def pick(variable, lead):
    """Return source IDs in preference order for this variable/lead."""
    if variable == "high":
        return ["om_icon", "nws", "om_ecmwf", "om_gfs", "bam", "hrrr"]
    if variable == "low":
        if lead <= 2:
            return ["om_gfs", "nws", "om_ecmwf", "om_icon", "bam", "hrrr"]
        if lead <= 5:
            return ["nws", "om_ecmwf", "om_gfs", "om_icon", "bam"]
        return ["om_ecmwf", "om_gfs", "om_icon", "bam"]
    if variable == "precip_amount":
        if lead <= 2:
            return ["hrrr", "om_icon", "om_ecmwf", "om_gfs", "bam"]
        if lead <= 5:
            return ["om_icon", "om_ecmwf", "om_gfs", "bam"]
        return ["om_gfs", "om_ecmwf", "om_icon", "bam"]
    if variable == "precip_prob":
        if lead <= 6:
            return ["nws", "om_ecmwf", "om_icon", "om_gfs", "bam"]
        return ["om_ecmwf", "om_icon", "om_gfs", "bam"]
    if variable == "cloud_cover":
        return ["om_icon", "om_ecmwf", "om_gfs", "bam"]
    return []


def confidence(spread_high):
    """Rate confidence by how far the models span on high temp."""
    if not spread_high or spread_high.get("n", 0) < 3:
        return "n/a"
    rng = spread_high["max"] - spread_high["min"]
    if rng <= 3:  return "High"
    if rng <= 6:  return "Med"
    if rng <= 10: return "Low"
    return "VLow"


def main():
    forecasts = json.load(open("data/forecasts.json"))
    latest = max(x["logged_date"] for x in forecasts)
    rows = [x for x in forecasts if x["logged_date"] == latest]
    by_lead = defaultdict(list)
    for r in rows:
        by_lead[r["lead_days"]].append(r)

    output = {"logged_date": latest, "days": []}

    print(f"\nCool Soil IQ — Blended Daily Forecast")
    print(f"Based on forecasts logged {latest}\n")
    header = f"{'Day':<6} {'Date':<12} {'High':>5} {'Low':>5} {'Precip':>7} {'Chance':>7} {'Confidence':<10}"
    print(header)
    print("-" * len(header))

    for lead in sorted(by_lead):
        day_rows = {r["source"]: r for r in by_lead[lead]}
        if not day_rows:
            continue
        sample = next(iter(day_rows.values()))
        day = {
            "lead_days":   lead,
            "target_date": sample["target_date"],
            "sources":     {},
            "spread":      {},
        }

        for variable in ("high", "low", "precip_amount", "precip_prob", "cloud_cover"):
            chosen_value, chosen_src = None, None
            for s in pick(variable, lead):
                r = day_rows.get(s)
                if r is not None and r.get(variable) is not None:
                    chosen_value, chosen_src = r[variable], s
                    break
            day[variable] = chosen_value
            if chosen_src:
                day["sources"][variable] = chosen_src
            all_vals = [r.get(variable) for r in day_rows.values() if r.get(variable) is not None]
            if len(all_vals) >= 2:
                day["spread"][variable] = {
                    "min": min(all_vals),
                    "max": max(all_vals),
                    "n":   len(all_vals),
                }

        day["confidence"] = confidence(day["spread"].get("high"))

        d_name = "Today" if lead == 0 else f"+{lead}"
        high_s = f"{day['high']}°" if day["high"] is not None else "—"
        low_s  = f"{day['low']}°"  if day["low"]  is not None else "—"
        pamt   = day["precip_amount"]
        pamt_s = f'{pamt:.2f}"' if pamt is not None else "—"
        pprob  = day["precip_prob"]
        pprob_s = f"{pprob}%" if pprob is not None else "—"
        print(f"{d_name:<6} {day['target_date']:<12} {high_s:>5} {low_s:>5} {pamt_s:>7} {pprob_s:>7} {day['confidence']:<10}")

        output["days"].append(day)

    Path("data").mkdir(exist_ok=True)
    with open("data/custom_forecast.json", "w") as fp:
        json.dump(output, fp, indent=2)

    print(f"\nSaved → data/custom_forecast.json ({len(output['days'])} days)")


if __name__ == "__main__":
    main()

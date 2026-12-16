"""
ensemble_pipeline.py — process GEFS individual members into the
quantities the directive calls for:
  - ensemble mean
  - ensemble spread (stdev)
  - P(wet) at various thresholds
  - probability of exceedance at heavy thresholds (0.10", 0.25", 0.50", 1.00")

Procedure:
  1. For each (station, init), collect the per-member daily APCP
     using apcp_semantics._gefs_mean_hourly (same 6-hour window
     decoding works for each member because member GRIBs share the
     ensemble-mean's accumulation structure).
  2. Build {(station, init_local_day): {member_id: daily_in}}.
  3. Compute ensemble statistics.

API:
  members_from_archive(member_ids: list[str]) -> dict:
    Returns {(station, init_iso): {local_day:
      {"members": {id: daily_in, ...}, "n_hours": int}}}

  ensemble_statistics(members_by_station_init_day) -> dict:
    Adds fields: ens_mean, ens_stdev, p_wet (trace), p_above_0_10,
    p_above_0_25, p_above_0_50, p_above_1_00, min_member, max_member.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import mean, pstdev
from zoneinfo import ZoneInfo

from backtest.apcp_semantics import _gefs_mean_hourly, MM_TO_IN

ET = ZoneInfo("America/Indiana/Indianapolis")

# Standard exceedance thresholds — defined once so downstream drivers
# use the same set (addresses directive #7 on heavy precipitation).
EXCEEDANCE_THRESHOLDS = (0.01, 0.10, 0.25, 0.50, 1.00)


def _daily_accum_per_init_member(records_by_model: dict[str, list[dict]]
                                   ) -> dict[tuple, dict[str, dict]]:
    """
    records_by_model: {member_id: [record, ...]} where each record is an
    APCP_srf archive row from one GEFS member.

    Returns {(station, init_iso): {local_day:
      {"members": {id: daily_in, ...}, "n_hours": int}}}
    """
    out: dict[tuple, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"members": {}, "n_hours": 0}))

    for member_id, records in records_by_model.items():
        # Decode this member's hourly accumulation by (station, init)
        fxx_vals_by_init = defaultdict(dict)
        for r in records:
            if r.get("variable") != "APCP_srf":
                continue
            fxx_vals_by_init[(r["station_id"], r["init_datetime"])][r["fxx"]] = r["value"]

        for (station, init_iso), fxx_vals in fxx_vals_by_init.items():
            hourly = _gefs_mean_hourly(fxx_vals)
            init_dt = datetime.fromisoformat(init_iso)
            day_sum = defaultdict(lambda: {"accum_mm": 0.0, "n_hours": 0})
            for fxx, mm_per_hour in hourly.items():
                if mm_per_hour is None:
                    continue
                valid_utc = init_dt + timedelta(hours=fxx)
                local_day = valid_utc.astimezone(ET).strftime("%Y-%m-%d")
                day_sum[local_day]["accum_mm"] += mm_per_hour
                day_sum[local_day]["n_hours"]  += 1
            for day, bucket in day_sum.items():
                out[(station, init_iso)][day]["members"][member_id] = \
                    round(bucket["accum_mm"] * MM_TO_IN, 4)
                # n_hours is the same across members for a given day
                out[(station, init_iso)][day]["n_hours"] = bucket["n_hours"]
    return out


def ensemble_statistics(members_by_sid: dict[tuple, dict[str, dict]]
                         ) -> dict[tuple, dict[str, dict]]:
    """
    Enrich each day record with ensemble statistics.
    Returns the same structure with additional keys per (sid, day):
      - ens_mean: float
      - ens_stdev: float
      - p_wet: fraction of members with daily > 0.01"
      - p_above_X: fraction exceeding each threshold in EXCEEDANCE_THRESHOLDS
      - min_member, max_member: scalar
    """
    enriched: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for sid, by_day in members_by_sid.items():
        for day, bucket in by_day.items():
            vals = list(bucket["members"].values())
            if not vals:
                continue
            rec = {
                "members":   dict(bucket["members"]),
                "n_hours":   bucket["n_hours"],
                "n_members": len(vals),
                "ens_mean":  round(mean(vals), 4),
                "ens_stdev": round(pstdev(vals), 4),
                "min_member": round(min(vals), 4),
                "max_member": round(max(vals), 4),
                "p_wet":     round(sum(1 for v in vals if v > 0.01) / len(vals), 3),
            }
            for t in EXCEEDANCE_THRESHOLDS:
                key = f"p_above_{t:.2f}".replace(".", "_")
                rec[key] = round(sum(1 for v in vals if v > t) / len(vals), 3)
            enriched[sid][day] = rec
    return enriched

"""
data_partitions.py — scientifically documented training / validation /
holdout partitions across the acquired historical window.

Directive #3: "Preserve the fall dataset as a documented development
population. Establish separate training, validation and untouched
holdout periods within the expanded historical population. Do not
repeatedly optimize against the final holdout."

Current acquired historical window: 2025-12-01 → 2026-12-16
(~13 months, with gaps only at 2026-12 which is in-progress).

Partition rationale:
  - DEV (development/exploratory): the Oct-Dec 2026 fall window
    where every initial algorithm was first fit. Already
    "contaminated" by repeated optimization; NEVER a valid final-
    accuracy claim.
  - TRAIN (model-fitting): Dec 2025 - Apr 2026 winter and Jul-Aug
    2026 summer. Algorithms fit here for forecast calibration.
  - VAL (validation): May-Jun 2026 spring + Sep 2026 early-fall.
    Used for model selection among candidate variants fit on TRAIN.
  - HOLDOUT (untouched final-evaluation): a block we have not yet
    scored against and WILL NOT optimize against. Reserved for
    confirmatory accuracy numbers.

**Standing rule:** any driver that reports a "best" methodology MUST
specify which partition it was selected on and which it was scored
on. Repeatedly fitting candidates on HOLDOUT voids the holdout.

Season assignments reflect Indiana (Köppen Dfa) climate:
  - Winter: Dec Jan Feb — stratiform, synoptic-driven, snow events
  - Spring: Mar Apr May — frontal, severe weather, mixed
  - Summer: Jun Jul Aug — convective, MCS, isolated storms
  - Fall:   Sep Oct Nov — frontal transitioning, hurricane remnants
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Partition:
    name: str
    year_months: tuple[str, ...]
    purpose: str
    frozen: bool = False   # True = scoring-only; never optimize against


DEV_FALL_2026 = Partition(
    name="DEV_fall2026",
    year_months=("2026-10", "2026-11", "2026-12"),
    purpose=(
        "Original exploratory window. EVERY variant through PR #~85 "
        "was fit and evaluated here. Repeated optimization has "
        "contaminated this set; it can be REPORTED for descriptive "
        "statistics but a 'best' methodology discovered here needs "
        "revalidation on an untouched partition."
    ),
    frozen=False,
)

TRAIN_WINTER_SUMMER = Partition(
    name="TRAIN",
    year_months=(
        "2025-12", "2026-01", "2026-02", "2026-03", "2026-04",    # winter/spring-early
        "2026-07", "2026-08",                                       # summer core
    ),
    purpose=(
        "Model-fitting dataset. New candidate algorithms fit their "
        "calibration coefficients, weights, or models HERE. Covers "
        "cold-season synoptic precipitation (Dec-Apr) + warm-season "
        "convective (Jul-Aug) to avoid season-specific overfitting."
    ),
    frozen=False,
)

VAL_SHOULDER_SEASON = Partition(
    name="VAL",
    year_months=(
        "2026-05", "2026-06",   # late spring severe
        "2026-09",              # early fall transition
    ),
    purpose=(
        "Validation dataset for MODEL SELECTION. Candidate variants "
        "that beat baselines on TRAIN are compared HERE; only the "
        "winner is advanced. Spring-severe and transition-season "
        "coverage challenges methods tuned to pure winter or pure "
        "summer regimes."
    ),
    frozen=False,
)

# Placeholder — the actual holdout block we RESERVE for final scoring.
# As of 2026-12-16 no HOLDOUT months are declared in the archive.
# Once further acquisitions come in (Jan 2027+), declare them here
# and freeze them immediately.
HOLDOUT_RESERVED = Partition(
    name="HOLDOUT",
    year_months=(),   # filled as new data lands and is set aside
    purpose=(
        "Untouched final-evaluation partition. NO driver may read "
        "from this partition during algorithm development. Variants "
        "that pass TRAIN+VAL selection are scored once on HOLDOUT; "
        "any failure here invalidates deployment. Once scored, a "
        "HOLDOUT month cannot be touched again — fresh acquired "
        "months replace used ones."
    ),
    frozen=True,
)

ALL_PARTITIONS = (DEV_FALL_2026, TRAIN_WINTER_SUMMER,
                   VAL_SHOULDER_SEASON, HOLDOUT_RESERVED)


def partition_of_month(year_month: str) -> str:
    """Return the partition name for a YYYY-MM string, or 'UNASSIGNED'."""
    for p in ALL_PARTITIONS:
        if year_month in p.year_months:
            return p.name
    return "UNASSIGNED"


def partition_of_date(d: date) -> str:
    return partition_of_month(d.strftime("%Y-%m"))


def months_in(partition_name: str) -> tuple[str, ...]:
    for p in ALL_PARTITIONS:
        if p.name == partition_name:
            return p.year_months
    return ()


def filter_by_partition(items: list, partition_name: str,
                          month_key: str = "target_date") -> list:
    """Return the subset of items whose month_key starts with a
    year-month in the named partition. month_key is the field holding
    an ISO date string; it must be month-prefixable (YYYY-MM-DD)."""
    months = set(months_in(partition_name))
    if not months:
        return []
    return [r for r in items
             if isinstance(r.get(month_key), str)
             and r[month_key][:7] in months]

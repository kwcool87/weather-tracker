"""Tests for the data-partition spec."""

from datetime import date

from backtest.data_partitions import (
    ALL_PARTITIONS, DEV_FALL_2026, TRAIN_WINTER_SUMMER, VAL_SHOULDER_SEASON,
    HOLDOUT_RESERVED, partition_of_month, partition_of_date, months_in,
    filter_by_partition,
)


def test_partitions_are_disjoint():
    """No year-month may appear in two partitions — that would be
    train-set contamination of val/test."""
    seen = set()
    for p in ALL_PARTITIONS:
        for ym in p.year_months:
            assert ym not in seen, f"{ym} appears in two partitions"
            seen.add(ym)


def test_dev_covers_fall_2026():
    assert "2026-10" in DEV_FALL_2026.year_months
    assert "2026-11" in DEV_FALL_2026.year_months
    assert "2026-12" in DEV_FALL_2026.year_months


def test_train_covers_winter_and_core_summer():
    """TRAIN mixes winter synoptic + summer convective to prevent
    season-specific overfitting."""
    for ym in ("2025-12", "2026-01", "2026-02", "2026-03", "2026-04",
                "2026-07", "2026-08"):
        assert ym in TRAIN_WINTER_SUMMER.year_months


def test_val_covers_shoulder_season():
    """Spring severe + fall transition."""
    for ym in ("2026-05", "2026-06", "2026-09"):
        assert ym in VAL_SHOULDER_SEASON.year_months


def test_holdout_is_frozen():
    """The HOLDOUT partition must be flagged frozen — scoring-only."""
    assert HOLDOUT_RESERVED.frozen is True
    # Other partitions are not frozen (can still be used in training
    # loops without voiding integrity).
    assert DEV_FALL_2026.frozen is False
    assert TRAIN_WINTER_SUMMER.frozen is False
    assert VAL_SHOULDER_SEASON.frozen is False


def test_partition_of_month_assigns_known_months():
    assert partition_of_month("2026-10") == "DEV_fall2026"
    assert partition_of_month("2026-01") == "TRAIN"
    assert partition_of_month("2026-05") == "VAL"


def test_partition_of_month_unassigned_for_unknown():
    """Months outside the declared partitions are UNASSIGNED."""
    assert partition_of_month("2024-06") == "UNASSIGNED"
    assert partition_of_month("2027-01") == "UNASSIGNED"


def test_partition_of_date_delegates_to_month():
    assert partition_of_date(date(2026, 7, 15)) == "TRAIN"
    assert partition_of_date(date(2026, 11, 1)) == "DEV_fall2026"


def test_filter_by_partition_selects_matching_rows():
    items = [
        {"target_date": "2026-01-15", "v": "a"},
        {"target_date": "2026-05-15", "v": "b"},
        {"target_date": "2026-11-15", "v": "c"},
    ]
    train = filter_by_partition(items, "TRAIN")
    val = filter_by_partition(items, "VAL")
    dev = filter_by_partition(items, "DEV_fall2026")
    assert [r["v"] for r in train] == ["a"]
    assert [r["v"] for r in val] == ["b"]
    assert [r["v"] for r in dev] == ["c"]


def test_filter_by_partition_handles_missing_key():
    items = [{"foo": "bar"}, {"target_date": "2026-05-01"}]
    assert len(filter_by_partition(items, "VAL")) == 1


def test_months_in_returns_tuple():
    assert isinstance(months_in("VAL"), tuple)
    assert months_in("not-a-partition") == ()

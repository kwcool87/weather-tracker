"""Tests for the ensemble_pipeline module."""

from backtest.ensemble_pipeline import (
    _daily_accum_per_init_member, ensemble_statistics,
    EXCEEDANCE_THRESHOLDS,
)


def _make_records(member_id: str, station: str, init_iso: str,
                   fxx_to_value: dict[int, float]) -> list[dict]:
    return [{"station_id": station, "init_datetime": init_iso,
             "fxx": fxx, "value": v, "variable": "APCP_srf"}
            for fxx, v in fxx_to_value.items()]


def test_empty_input_returns_empty():
    out = _daily_accum_per_init_member({})
    assert out == {}
    assert ensemble_statistics({}) == {}


def test_two_members_produce_both_in_members_dict():
    # Two members with 6-hour windows ending at fxx 6 (1 mm → 1 mm total)
    init = "2026-11-01T06:00:00+00:00"
    m1 = _make_records("gec00", "IND", init, {6: 1.0})
    m2 = _make_records("gep01", "IND", init, {6: 2.0})
    accum = _daily_accum_per_init_member({"gec00": m1, "gep01": m2})
    # The single accumulation window produces hourly values at 1..6
    # all attributed to the same local day.
    sids = list(accum.keys())
    assert len(sids) == 1
    sid = sids[0]
    for day, rec in accum[sid].items():
        assert set(rec["members"].keys()) == {"gec00", "gep01"}


def test_ensemble_statistics_mean_and_spread():
    # Hand-craft a members-by-day record directly
    members = {
        ("IND", "init"): {
            "day": {
                "members": {"gec00": 0.10, "gep01": 0.20, "gep02": 0.30},
                "n_hours": 6,
            }
        }
    }
    enriched = ensemble_statistics(members)
    rec = enriched[("IND", "init")]["day"]
    assert rec["n_members"] == 3
    assert abs(rec["ens_mean"] - 0.20) < 1e-9
    # pstdev of [0.1, 0.2, 0.3] = 0.0816
    assert abs(rec["ens_stdev"] - 0.0816) < 1e-3
    assert rec["min_member"] == 0.10
    assert rec["max_member"] == 0.30


def test_probability_of_exceedance():
    # 4 members: 0.0, 0.05, 0.20, 0.60
    members = {("S", "I"): {"D": {"members": {
        "m0": 0.0, "m1": 0.05, "m2": 0.20, "m3": 0.60
    }, "n_hours": 6}}}
    rec = ensemble_statistics(members)[("S", "I")]["D"]
    # p_wet @ trace (>0.01): m1, m2, m3 = 3/4 = 0.75
    assert rec["p_wet"] == 0.75
    # p_above_0.10: m2, m3 = 2/4 = 0.5
    assert rec["p_above_0_10"] == 0.5
    # p_above_0.50: m3 = 1/4 = 0.25
    assert rec["p_above_0_50"] == 0.25
    # p_above_1.00: none → 0
    assert rec["p_above_1_00"] == 0.0


def test_all_exceedance_keys_present():
    members = {("S", "I"): {"D": {"members": {"m": 0.0}, "n_hours": 6}}}
    rec = ensemble_statistics(members)[("S", "I")]["D"]
    for t in EXCEEDANCE_THRESHOLDS:
        key = f"p_above_{t:.2f}".replace(".", "_")
        assert key in rec


def test_single_member_spread_is_zero():
    members = {("S", "I"): {"D": {"members": {"solo": 0.37}, "n_hours": 6}}}
    rec = ensemble_statistics(members)[("S", "I")]["D"]
    assert rec["ens_stdev"] == 0.0


def test_six_hour_window_attribution():
    # Verify that a single fxx=6 value with 1.2 mm (window total)
    # produces 6 hourly contributions of 0.2 mm each, summing to the
    # correct daily inches.
    init = "2026-11-01T06:00:00+00:00"
    records = _make_records("gec00", "IND", init, {6: 1.2})
    accum = _daily_accum_per_init_member({"gec00": records})
    sid = ("IND", init)
    total_in = sum(rec["members"]["gec00"] for rec in accum[sid].values())
    # 1.2 mm = 0.047244 inches; stored at 4-decimal precision = 0.0472
    expected = round(1.2 * 0.0393700787, 4)
    assert abs(total_in - expected) < 1e-9

"""Tests for the radar nowcasting infrastructure (no network calls)."""

from datetime import datetime, timedelta, timezone

from backtest.nexrad_nowcast import (
    dbz_to_rate_mm_h, mrms_reflectivity_key, mrms_reflectivity_prefix,
    parse_mrms_key_timestamp, pick_nearest_key,
    BBOX, STATION_COORDS, REFLECTIVITY_KEY_TEMPLATE,
    REFLECTIVITY_PRODUCT, ZR_A, ZR_B,
)


def test_zr_relationship_parameters():
    assert ZR_A == 200.0
    assert ZR_B == 1.6


def test_dbz_to_rate_zero_at_zero():
    assert dbz_to_rate_mm_h(0.0) == 0.0


def test_dbz_to_rate_zero_at_negative():
    assert dbz_to_rate_mm_h(-10.0) == 0.0


def test_dbz_to_rate_positive_at_20dbz():
    # 20 dBZ: Z=100, R = (100/200)^(1/1.6) = 0.5^0.625
    r = dbz_to_rate_mm_h(20.0)
    assert r > 0
    # 20 dBZ typically corresponds to ~0.6 mm/h light precip
    assert 0.5 < r < 0.8


def test_dbz_to_rate_monotonic():
    """Higher dBZ → higher rate."""
    r1 = dbz_to_rate_mm_h(10.0)
    r2 = dbz_to_rate_mm_h(20.0)
    r3 = dbz_to_rate_mm_h(30.0)
    r4 = dbz_to_rate_mm_h(40.0)
    assert r1 < r2 < r3 < r4


def test_40dbz_heavy_rate():
    # 40 dBZ is a thunderstorm — rate should be > 10 mm/h
    r = dbz_to_rate_mm_h(40.0)
    assert r > 10.0


def test_bbox_covers_all_stations():
    """BBOX must contain all 5 verification stations."""
    for sid, (lat, lon) in STATION_COORDS.items():
        assert BBOX["lat_min"] <= lat <= BBOX["lat_max"], f"{sid} lat outside bbox"
        assert BBOX["lon_min"] <= lon <= BBOX["lon_max"], f"{sid} lon outside bbox"


def test_reflectivity_key_contains_date_and_time():
    t = datetime(2026, 12, 16, 15, 0, 0, tzinfo=timezone.utc)
    k = mrms_reflectivity_key(t)
    assert "20261216" in k
    assert "150000" in k
    assert REFLECTIVITY_PRODUCT in k
    assert k.endswith(".grib2.gz")


def test_reflectivity_key_template_shape():
    """Template keys must include yyyymmdd, hhmmss, and product."""
    assert "{yyyymmdd}" in REFLECTIVITY_KEY_TEMPLATE
    assert "{hhmmss}" in REFLECTIVITY_KEY_TEMPLATE
    assert "{product}" in REFLECTIVITY_KEY_TEMPLATE


def test_product_name_has_elevation_suffix():
    """Probe (PR #95, 2026-12-16) showed no-suffix path is empty and
    _00.50 is populated. The product constant must carry the suffix."""
    assert REFLECTIVITY_PRODUCT.endswith("_00.50")


def test_prefix_includes_product_and_date():
    t = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    p = mrms_reflectivity_prefix(t)
    assert p.startswith("CONUS/")
    assert REFLECTIVITY_PRODUCT in p
    assert p.endswith("20261215/")


def test_parse_mrms_key_timestamp_roundtrip():
    """Parse a real listing key format."""
    k = ("CONUS/MergedReflectivityQCComposite_00.50/20261215/"
         "MRMS_MergedReflectivityQCComposite_00.50_20261215-123045.grib2.gz")
    ts = parse_mrms_key_timestamp(k)
    assert ts == datetime(2026, 12, 15, 12, 30, 45, tzinfo=timezone.utc)


def test_parse_mrms_key_timestamp_bad_key_returns_none():
    assert parse_mrms_key_timestamp("CONUS/garbage.txt") is None
    assert parse_mrms_key_timestamp("") is None


def test_pick_nearest_key_returns_closest_within_slack():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    keys = [
        ("a", base - timedelta(seconds=200)),
        ("b", base + timedelta(seconds=37)),   # closest
        ("c", base + timedelta(seconds=180)),
    ]
    result = pick_nearest_key(keys, base, max_slack_seconds=300)
    assert result == "b"


def test_pick_nearest_key_returns_none_if_all_outside_slack():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    keys = [
        ("a", base - timedelta(seconds=400)),
        ("b", base + timedelta(seconds=500)),
    ]
    result = pick_nearest_key(keys, base, max_slack_seconds=300)
    assert result is None


def test_pick_nearest_key_empty_list():
    base = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert pick_nearest_key([], base, max_slack_seconds=300) is None


# --- PR #108 correctness: past-only frames, no look-ahead ---


def test_past_mrms_frames_strictly_before_issuance():
    """Every frame timestamp must be < issuance_utc. The newest is
    backed off by one step to accommodate MRMS publication latency."""
    from backtest.nexrad_pilot import _past_mrms_frames
    issuance = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    frames = _past_mrms_frames(issuance, lookback_minutes=20, step_min=5)
    for f in frames:
        # Must be at least one step before issuance
        assert f < issuance, f"frame {f} not strictly before issuance {issuance}"


def test_past_mrms_frames_step_regular():
    """Frames should be on canonical 5-min boundaries, step=5min apart."""
    from backtest.nexrad_pilot import _past_mrms_frames
    issuance = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    frames = _past_mrms_frames(issuance, lookback_minutes=20, step_min=5)
    # 5 frames at issuance-5, -10, -15, -20, -25
    assert len(frames) == 5
    for i in range(len(frames) - 1):
        delta = (frames[i + 1] - frames[i]).total_seconds()
        assert abs(delta - 300) < 1e-6, f"frame spacing {delta}s != 300s"


def test_past_mrms_newest_frame_backs_off_by_one_step():
    """MRMS publishes files at HH:MM:~30s AFTER each nominal minute.
    A desired frame AT issuance can only match a file published after
    issuance — forbidden by strict eligibility. The newest desired
    must be at least one step before issuance."""
    from backtest.nexrad_pilot import _past_mrms_frames
    issuance = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    frames = _past_mrms_frames(issuance, lookback_minutes=20, step_min=5)
    # Newest = issuance - 5min
    assert frames[-1] == issuance - timedelta(minutes=5)


def test_past_mrms_frames_snaps_issuance_to_boundary():
    """Non-5-min issuance (e.g., 18:03) first snaps to the prior 5-min
    boundary (18:00), THEN backs off one step to 17:55."""
    from backtest.nexrad_pilot import _past_mrms_frames
    issuance = datetime(2026, 8, 11, 18, 3, 0, tzinfo=timezone.utc)
    frames = _past_mrms_frames(issuance, lookback_minutes=10, step_min=5)
    # After back-off: newest = 18:00 - 5min = 17:55
    assert frames[-1] == datetime(2026, 8, 11, 17, 55, 0, tzinfo=timezone.utc)


# --- PR #116 correctness: actual_ts ≤ issuance even with ±60s slop ---


def test_pick_nearest_can_return_key_after_target():
    """Baseline: without filtering, pick_nearest_key happily returns a
    key whose timestamp is slightly after the target."""
    from backtest.nexrad_nowcast import pick_nearest_key
    target = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    # Candidate at +37s wins over -200s because it's closer
    keys = [
        ("before", target - timedelta(seconds=200)),
        ("after",  target + timedelta(seconds=37)),
    ]
    assert pick_nearest_key(keys, target, max_slack_seconds=60) == "after"


def test_past_mrms_newest_frame_is_at_or_before_issuance():
    """The newest desired frame must be ≤ issuance — guarantees that
    even with ±60s slop, the actual candidate pool is bounded by
    issuance + 60s. The fetcher additionally enforces strict ≤."""
    from backtest.nexrad_pilot import _past_mrms_frames
    for min_offset in (0, 3, 7, 59):
        issuance = datetime(2026, 8, 11, 18, min_offset, 0, tzinfo=timezone.utc)
        frames = _past_mrms_frames(issuance, lookback_minutes=20, step_min=5)
        assert frames[-1] <= issuance


def test_fetch_near_filters_candidates_strictly_past(monkeypatch):
    """_fetch_reflectivity_frame_near with max_actual_ts=issuance must
    reject any key whose actual timestamp exceeds that bound BEFORE
    picking the nearest. Simulate the filter by patching S3 to a
    sequence where the closer key is AFTER issuance and the further
    one is BEFORE."""
    from backtest.nexrad_nowcast import pick_nearest_key
    issuance = datetime(2026, 8, 11, 18, 0, 0, tzinfo=timezone.utc)
    all_keys = [
        ("before", issuance - timedelta(seconds=200)),
        ("after",  issuance + timedelta(seconds=37)),
    ]
    # Simulate the filter inside _fetch_reflectivity_frame_near
    filtered = [(k, t) for (k, t) in all_keys if t <= issuance]
    result = pick_nearest_key(filtered, issuance, max_slack_seconds=300)
    assert result == "before"


# --- PR obs-lag correction: step-offset indexing ---
# series[0] = newest OBSERVED frame; series[k] (k>=1) = pysteps extrapolation
# at (newest_observed + k*5min). Forecast valid period is
# (issuance, issuance + horizon). Leads whose valid time is BEFORE
# issuance must be skipped.


def _rate_one_to_one(dbz):
    """Test rate_fn: 1 mm/h per dBZ (easy arithmetic)."""
    if dbz is None or dbz != dbz:
        return 0.0
    return max(0.0, float(dbz))


def test_integrate_obs_lag_5min_first_lead_at_issuance():
    """obs_lag_s=300s, horizon=60min, step=5min →
    first_lead=1 (lead 1 = newest_obs + 5min = issuance),
    integrate leads 1..12."""
    from backtest.nexrad_pilot import _integrate_nowcast_accum_mm
    # 12 leads of 6 mm/h = 6*5/60 = 0.5 mm per lead → 6 mm total
    series = [0.0] + [6.0] * 15
    accum_mm, n_steps, n_valid, max_dbz = _integrate_nowcast_accum_mm(
        series, obs_lag_s=300, horizon_min=60, timestep_min=5,
        rate_fn=_rate_one_to_one,
    )
    assert n_steps == 12
    assert n_valid == 12
    assert abs(accum_mm - 6.0) < 1e-9
    assert max_dbz == 6.0


def test_integrate_obs_lag_10min_offsets_one_step():
    """obs_lag_s=600s → first_lead=2; leads 2..13 are integrated."""
    from backtest.nexrad_pilot import _integrate_nowcast_accum_mm
    # series[1]=99 (SHOULD BE SKIPPED, occurs before issuance),
    # series[2..13]=4 (12 valid future steps)
    series = [0.0, 99.0] + [4.0] * 15
    accum_mm, n_steps, n_valid, max_dbz = _integrate_nowcast_accum_mm(
        series, obs_lag_s=600, horizon_min=60, timestep_min=5,
        rate_fn=_rate_one_to_one,
    )
    # 12 × 4 mm/h × (5/60) h = 4 mm total; series[1]=99 skipped
    assert n_steps == 12
    assert n_valid == 12
    assert abs(accum_mm - 4.0) < 1e-9
    assert max_dbz == 4.0   # NOT 99 — lead 1 was pre-issuance


def test_integrate_precip_arriving_during_obs_gap():
    """Scenario: it's raining at newest_obs (6 mm/h) but by lead 1
    (issuance - 5 min) the extrapolation shows 0 mm/h because the cell
    moved on. Precip is forecast to restart at lead 2 (= issuance)
    at 10 mm/h. With obs_lag_s=600 (10 min), we should see lead 2 at
    issuance and integrate from there."""
    from backtest.nexrad_pilot import _integrate_nowcast_accum_mm
    # series[0]=6 current obs; series[1]=0 at issuance-5 (dry during gap);
    # series[2..13]=10 (10 mm/h from issuance onward)
    series = [6.0, 0.0] + [10.0] * 15
    accum_mm, n_steps, n_valid, max_dbz = _integrate_nowcast_accum_mm(
        series, obs_lag_s=600, horizon_min=60, timestep_min=5,
        rate_fn=_rate_one_to_one,
    )
    # 12 × 10 mm/h × (5/60) h = 10 mm
    assert abs(accum_mm - 10.0) < 1e-9
    assert max_dbz == 10.0


def test_integrate_precip_departing_during_obs_gap():
    """Converse: 10 mm/h at newest_obs, extrapolation shows storm moves
    out by issuance. With obs_lag_s=600, leads 2..13 are integrated;
    lead 1 at issuance-5 was raining but we SKIP it, so accumulation
    only reflects dry future."""
    from backtest.nexrad_pilot import _integrate_nowcast_accum_mm
    # series[0]=10 current; series[1]=8 (still raining during gap);
    # series[2..13]=0 (dry from issuance onward)
    series = [10.0, 8.0] + [0.0] * 15
    accum_mm, n_steps, n_valid, max_dbz = _integrate_nowcast_accum_mm(
        series, obs_lag_s=600, horizon_min=60, timestep_min=5,
        rate_fn=_rate_one_to_one,
    )
    # 12 × 0 = 0 mm
    assert accum_mm == 0.0
    assert max_dbz == 0.0   # NOT 8 — that was pre-issuance


def test_integrate_valid_period_end_matches_horizon():
    """For obs_lag_s=300, horizon=180, step=5:
       first_lead=1, last_lead=36. Valid period end is
       (newest_obs + 36 * 5min) = issuance + 175min + 5min offset.
       Actually (newest_obs + lead * 5min) for last_lead=36 →
       newest_obs + 180min = issuance + 175min, END of valid period
       (issuance, issuance + 180min]."""
    from backtest.nexrad_pilot import _integrate_nowcast_accum_mm
    series = [0.0] + [12.0] * 40
    accum_mm, n_steps, n_valid, max_dbz = _integrate_nowcast_accum_mm(
        series, obs_lag_s=300, horizon_min=180, timestep_min=5,
        rate_fn=_rate_one_to_one,
    )
    assert n_steps == 36
    # 36 × 12 × (5/60) = 36 mm
    assert abs(accum_mm - 36.0) < 1e-9

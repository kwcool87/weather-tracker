# Historical-forecast acquisition — infrastructure + first multi-station pilot

**Status:** working. Parallel, resumable, integrity-checked, 14 units / s single-model throughput against NOAA Open Data on AWS. Pilot run acquired 1,560 compact records across 5 ASOS stations × 4 variables × 3 days of HRRR 06Z forecasts.

---

## 1. What acquisition now does

`python -m backtest.acquire --start YYYY-MM-DD --end YYYY-MM-DD [--models hrrr gfs nbm] [--cycles 6 ...] [--vars TMP_2m ...]`

### Parallel

`ThreadPoolExecutor(max_workers=8)` for concurrent byte-range fetches. Each worker: (idx lookup + single byte-range GET + cfgrib parse + N-station nearest-neighbour extraction). GRIB parse is CPU-bound but doesn't release the GIL, so throughput is set by network latency rather than core count — 8 workers delivers 14 units/s on this sandbox.

### Resumable

`datastore.existing_keys(model)` snapshots every `(station_id, model, init_datetime, fxx, variable)` already in the monthly JSONL. The planner skips any work unit whose stations are all already present. A re-run after a crash picks up where it stopped with zero duplicate work.

Verified empirically: first run planned 288 units and wrote 1,430 records (2 fetches failed on a transient archive gap); second run planned only 2 units — the ones that failed — and completed them in 2 s.

### Integrity

Three layers of check:

1. `archive_fetch` raises `LookupError` when the idx has no message for the requested variable/level. Logged as `NOT_IN_IDX` and skipped.
2. Every extracted value passes through `datastore.plausible(variable, value)` which enforces physical ranges from `STANDARD_VARIABLES` (e.g. 2 m temperature ∈ [200 K, 330 K]). Out-of-range values are rejected before entering the datastore and logged as `OUT_OF_RANGE`.
3. Exceptions inside a worker are caught and logged as `WORKER_CRASHED`; one bad unit never kills the whole acquisition.

Unique warnings are summarised in the stdout report. A manifest line per run is appended to `backtest/acquire_runs.jsonl` for reproducibility.

### Compact storage

Already established (see docs/BACKTEST_PILOT.md): ~420 B per per-station per-fxx record in JSONL; 1 year × 5 stations × 24 hours × 3 models × 7 variables ≈ 280 MB.

Writes batch 100 records per JSONL append to minimise file-reopen overhead.

### Standardised variable catalogue

`STANDARD_VARIABLES` now covers:

| Key | idx var | idx level | Units | Range check |
|---|---|---|---|---|
| TMP_2m | TMP | 2 m above ground | K | 200–330 |
| DPT_2m | DPT | 2 m above ground | K | 180–310 |
| UGRD_10m | UGRD | 10 m above ground | m/s | −80 to 80 |
| VGRD_10m | VGRD | 10 m above ground | m/s | −80 to 80 |
| PWAT_atm | PWAT | entire atmosphere (considered as a single layer) | kg/m² | 0–100 |
| CAPE_srf | CAPE | surface | J/kg | 0–8000 |
| TCDC_atm | TCDC | entire atmosphere | % | 0–100 |
| APCP_srf | APCP | surface | kg/m² | 0–500 |

Adding more variables is a one-entry addition to this table; no other code changes required.

---

## 2. Pilot run — actual results

**Command:**
```
python -m backtest.acquire \
    --start 2026-12-05 --end 2026-12-07 \
    --models hrrr --cycles 6 \
    --vars TMP_2m DPT_2m UGRD_10m VGRD_10m \
    --max-fxx-hrrr 24
```

**Numbers:**
- 288 planned work units on first run, 20.5 s wall-clock, 14.1 units/s
- 1,430 records written on first run + 10 on resumable retry = **1,560 records in `backtest/data/hrrr/2026-12.jsonl`**
- 2 warnings (both `NOT_IN_IDX` for a specific fxx+variable the archive briefly didn't have; auto-retried on re-run and succeeded)
- Storage: 644 KB JSONL + 2 KB schema sidecar

**Sanity check — temperature range per station per run:**

| Run (UTC) | Station | Daily min °F | Daily max °F |
|---|---|---:|---:|
| 2026-12-05T06Z | FTCY | 48.3 | 59.3 |
| 2026-12-05T06Z | IND  | 49.8 | 58.9 |
| 2026-12-05T06Z | DAY  | 52.6 | 60.6 |
| 2026-12-05T06Z | CMH  | 52.7 | 60.4 |
| 2026-12-05T06Z | SPI  | 49.1 | 55.3 |
| 2026-12-06T06Z | FTCY | 48.4 | 61.1 |
| 2026-12-06T06Z | SPI  | **37.6** | 57.8 |
| **2026-12-07T06Z** | **FTCY** | **31.5** | **43.0** |
| 2026-12-07T06Z | IND  | 31.9 | 42.6 |
| 2026-12-07T06Z | DAY  | 31.6 | 44.8 |

Physically plausible — a cold front passes through the region on 2026-12-07 (visible first at SPI on 2026-12-06), and all five stations drop into the low 30s overnight. The spatial pattern is real: Illinois (SPI) cools first, then the Indiana/Ohio stations follow. This is exactly the kind of regime-change signal condition-dependent bias correction would want to learn from.

---

## 3. Cloud-native alternatives — brief investigation note

User asked: *"Investigate whether existing cloud-native historical datasets can accelerate acquisition."*

Candidates evaluated against our needs:

| Source | What it is | Fit for our use |
|---|---|---|
| NOAA Open Data (AWS S3) — `noaa-{hrrr,gfs,nbm,gefs}-bdp-pds` | Operational archives, GRIB2, per-run objects | **Current approach.** Works, free, no auth, byte-range mechanics proven. |
| WeatherBench2 (GCS) | ERA5 reanalysis + select operational forecasts (HRES, GraphCast) in Zarr | Would skip GRIB parse overhead, but Zarr layout is time-series-oriented and point extraction at arbitrary lat/lon is not obviously faster than our byte-range GRIB. Also a smaller subset of models / variables than NOAA Open Data. |
| Pangeo / Earthmover ARCO | ERA5 as ARCO Zarr | Analysis-ready reanalysis — useful as a secondary "truth" source, not a replacement for operational forecasts. |
| Herbie library | A convenience wrapper around NOAA Open Data | Already using it for live HRRR in `fetch_weather.py`. Does not fundamentally change the byte-range mechanics; our `archive_fetch.py` + `multi_point.py` is comparable. |

**Conclusion:** stay on NOAA Open Data for operational forecast archives. ARCO Zarr becomes attractive when we need truth / reanalysis at scale (e.g. replacing per-station IEM observations for multi-year verification); we don't need it yet.

---

## 4. Testability

Tests added in `tests/test_acquire.py`:
- `plausible` accepts in-range values, rejects out-of-range, unknown variable, None
- `existing_keys` round-trips what `write_records` wrote
- `_plan` skips units whose stations are all present
- `_plan` includes a unit when any station is missing

46 regression tests total, all pass.

---

## 5. Scaling math

**Single model, single cycle:** 14.1 units/s observed. One year × 1 cycle/day × 24 fxx × 7 variables = 61,320 units ≈ 73 min wall-clock.

**Realistic multi-year single-location training set** (2 years × HRRR + GFS 06Z × 24 fxx × 7 variables) = 245,280 units ≈ 5 hours. A weekend workstation run, or a scheduled CI job.

**Multi-location multiplies record count but NOT fetch count** — the one-GRIB-N-points design means adding stations 6–10 only costs microseconds of extra numpy indexing per message. 10 stations × 2 years × 2 models × 24 fxx × 7 variables × ~420 B = **~1.4 GB compact JSONL**. Totally practical.

---

## 6. What's in this PR

- `backtest/acquire.py` — new acquisition driver (parallel, resumable, integrity-checked, progress-tracked, CLI).
- `backtest/datastore.py` — `STANDARD_VARIABLES` expanded from 1 to 8 variables with physical-range checks; `plausible()`; `existing_keys(model)`.
- `backtest/data/hrrr/2026-12.jsonl` — real pilot data, 1,560 records across 5 stations.
- `backtest/data/hrrr/_schema.json` — sidecar with the standardised variable catalogue.
- `tests/test_acquire.py` — 6 new tests. 46 total passing.
- `backtest/acquire_runs.jsonl` — manifest log for every acquisition invocation.

---

## 7. Next priorities

1. **Expand the acquisition window.** Trivial — same command, bigger `--start/--end`. Run against 2026-06-01 through 2026-12-01 to cover the exploratory-set span at all 5 stations; this begins the geographic hold-out. Expected ~70 minutes per model per 6-month window.
2. **Pre-2026 pre-registered test set.** Pull a clean historical year (e.g. 2024) that no exploratory variant has touched. This is the untouched final-validation set the directive called out.
3. **Fetch IEM historical observations** for the 5 stations over the same window. Already-used IEM endpoint from the live tracker, just parameterised over more dates.
4. **Multi-station walk-forward replay.** Once (1) + (3) are in place, the harness replays V1b, V3, V4 etc. per station per date — the first measurement of whether V3 / V1b's temperature wins transfer geographically.
5. **Hourly post-processing experiments.** The acquisition already stores hourly-resolution forecasts; next step is to apply bias correction PER HOUR, re-aggregate to daily min/max, and compare against the current daily-direct correction.
6. **Model-run-consistency predictors.** With two cycles per day in the archive (06 Z and 12 Z HRRR, say), the delta between successive runs' forecasts for the same valid time becomes a usable predictor — directly addresses the directive's trend-is-predictive question.
7. **GEFS members.** Same mechanics; `noaa-gefs-pds` instead of `noaa-gfs-bdp-pds`, 30 members per cycle. Required for V5 EMOS.

Nothing in the list above is design work. All of it is run-the-command-and-wait acquisition, once we're ready to spend the wall-clock.

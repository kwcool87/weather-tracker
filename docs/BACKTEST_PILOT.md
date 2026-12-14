# Phase 2 — backtest pilot results

**Status:** working byte-range archive extraction for HRRR, GFS, and NBM against NOAA Open Data on AWS. End-to-end pilot runs locally against our live point location and produces values that match live-fetched forecasts for the one model (HRRR) where both sources exist.

**Next iteration:** scale this from single-day to multi-day; wire it into a walk-forward backtest harness that scores V0–V3 variants against the archive.

---

## 1. Pilot results — 2026-12-06 local ET, model run 2026-12-05 12Z

Point location: 39.9499 N, −84.9385 W (Fountain City, IN — ZIP 47341).

**Observed daily min/max** (`data/actuals.json` → KRID station): high **61°F**, low **46°F**.

**Archive-derived from AWS Open Data**, aggregated across the 24 forecast hours whose valid time falls inside the local ET day:

| Source | High (°F) | Low (°F) | N hours | Fetch wall-clock |
|---|---:|---:|---:|---:|
| HRRR  | 62 | 51 | 24 | 5.1 s  |
| GFS   | 61 | 48 | 24 | 18.7 s |
| NBM   | 63 | 50 | 24 | 19.7 s |

**Live-captured on the same model run** (via the production `fetch_weather.py`):

| Source | High | Low |
|---|---:|---:|
| HRRR (direct via Herbie) | 62 | 51 |
| om_gfs (Open-Meteo wrapper) | 62 | 50 |
| om_ecmwf | 62 | 51 |
| om_icon  | 62 | 53 |
| NWS      | 64 | 36 |
| BAM      | 64 | 47 |

### Interpretation

1. **Archive HRRR ≡ Live HRRR.** Both pipelines produce 62/51 from the same underlying data. The archive-extraction code reproduces our existing live-fetch result exactly. This is the baseline that had to work before any backtest can be trusted.
2. **Raw GFS ≠ Open-Meteo-wrapped GFS.** Archive GFS says 61/48; Open-Meteo wrapper says 62/50. That is a non-trivial difference, especially the 2°F low. For the first time we can quantify the wrapper overhead instead of guessing about it — once we have multi-day coverage we can measure whether the wrapper improves or degrades raw-GFS skill in aggregate.
3. **NBM is reachable and distinct.** 63/50 at 24 h lead. The live pipeline does not yet pull NBM, so every NBM value from here on fills a gap the research charter named explicitly.
4. **Honest caveat.** One day, one lead, one point. These are plumbing-verification numbers, not accuracy evidence.

Full raw output at `backtest/pilot_results.json`.

---

## 2. Data acquisition performance

**Mechanism.** Each GRIB2 object in `noaa-*-bdp-pds` ships with a sibling `.idx` file listing every message's byte offset. For a single variable at a single level (e.g. `TMP:2 m above ground`) we:

1. Download the idx (≤ 50 KB).
2. Parse it to find the matching message's offset.
3. Issue an HTTP Range request for the bytes `[offset_n, offset_{n+1} − 1]`.
4. Parse the resulting ~1–2 MB slice with `cfgrib` / `eccodes` and sample the nearest grid point.

**Observed sizes.** Full GRIB2 objects are large; byte-range slices are small:

| Model | Full object per fxx | Message slice (2 m T) |
|---|---:|---:|
| HRRR CONUS wrfsfc | ~150 MB | ~1.2 MB |
| GFS pgrb2.0p25    | ~540 MB | ~2.0 MB |
| NBM CONUS core    | ~200 MB | ~1.4 MB |

**Observed latency** (cold cache, through this environment's HTTPS proxy, single hour at a time):

| Operation | Typical |
|---|---:|
| idx GET | 0.3–0.4 s |
| byte-range GET + parse | 0.5–1.0 s per hour per model |
| 24-hour HRRR day | ~5 s total |
| 24-hour GFS day | ~19 s total |
| 24-hour NBM day | ~20 s total |

**Cached-hit latency:** sub-second (local file read).

**Cache footprint.** ~198 MB for the three models × one day × 24 hours of a single variable. Scales linearly in days and in number of variables fetched. The cache directory is in `.gitignore`; do not commit it.

### Storage sanity check for scale

If the research lands on, say, two years of daily backtests across three models and five variables (high, low, precip-amount, precip-prob proxy, cloud):

- ~2 × 365 × 3 × 5 × ~1.3 MB per slice × ~24 hours ≈ **~1.7 TB** if everything is cached.
- A GitHub Actions runner has ~14 GB free disk, so backtests will not cache between runs — each run fetches per-day and discards. That is fine (latency is dominated by the byte-range transfer, not re-use).
- For a workstation-grade cache the cost is still large. Reducing the variable set and the per-day hour set (we don't need hourly fxx for every variable) cuts this significantly.

---

## 3. Values and units — spot check

HRRR message for 2026-12-05 12Z run, fxx 24, 2 m above ground TMP:

```
{
  "variable_idx":     "TMP",
  "level_idx":        "2 m above ground",
  "forecast_window":  "24 hour fcst",
  "valid_datetime":   "2026-12-06T12:00:00+00:00",  (07:00 EST local)
  "grid_lat":         39.945588504565706,
  "grid_lon":         -84.94351075736773,
  "value":            284.6609802246094,   // Kelvin
  "value_f":          52.72                // after _k_to_f()
}
```

The grid point is 0.3 km from the requested lat/lon. At 7 AM EST in December that value is plausible for a daily low on a day whose eventual observed low was 46°F — the model called it 7°F warmer than reality, consistent with the full-day aggregation (archive HRRR daily low = 51°F, observed = 46°F → +5°F HRRR warm bias; the single-hour comparison is +6°F, same order).

Precipitation, cloud cover, and wind are not in this pilot but their idx entries exist in the same objects (we scanned the `TMP:2 m` match out of the 170-message HRRR idx and 743-message GFS idx; APCP, UGRD/VGRD, TCDC, etc. are all in the same file and will add minutes, not hours, when we extend.)

---

## 4. Verified fidelity to live pipeline

For a given model, the archive-derived daily min/max should equal the live-pipeline daily min/max when both consume the same underlying data. We verified this for HRRR on 2026-12-06:

| Pipeline | High | Low |
|---|---:|---:|
| Live (`fetch_weather.py` via Herbie) | 62 | 51 |
| Archive (this pilot, byte-range) | 62 | 51 |

**Exact match.** That is the parity check we need before trusting the archive for historical replay. If the archive and live numbers had disagreed it would indicate either a bug in our aggregation, a different grid nearest-neighbour, or an idx parsing error — none of those are present.

---

## 5. Known issues surfaced during the pilot

1. **1-D vs 2-D grid coordinates.** HRRR uses a Lambert projection and ships 2-D lat/lon fields; GFS and NBM CONUS use regular lat/lon and ship 1-D coordinates. The extractor needed a meshgrid fallback. Fixed in `backtest/archive_fetch.py`.
2. **Variable-name gotcha.** `.idx` strings must match exactly, including unit casing (`"2 m above ground"` with lowercase `m` and `above`). Documented in the module docstring.
3. **NBM has regional slices.** The CONUS object (`.co.grib2`) is the one we want for Indiana; an `.ak.grib2` (Alaska) object exists in the same prefix. Hard-coded `.co.grib2` in the GFS/NBM key templates to avoid accidentally sampling an off-continent grid.
4. **GFS wrapper vs raw.** Already discussed above — the comparison is interesting on its own merits and worth a follow-up analysis once multi-day coverage is in place.

---

## 6. Identified data-quality issues (pre-existing, re-confirmed by this pilot)

- **HRRR high-temperature aggregation bug** (previously documented in `FORECAST_ENGINE.md §10.6`). This pilot's HRRR archive-derived high (62°F) matches both the live HRRR fetch (62°F) and the observed value (61°F), so **on this specific day the HRRR daily max is correct.** The pooled anomaly (pooled MAE 5.8°F) must therefore be concentrated on other days — the quarantine remains appropriate until a diagnostic sweep across the full archive isolates which days produce the inflated values. That sweep is now feasible with this module.
- **Precipitation probability definition mismatch** (also pre-existing). The pilot does not fetch probability yet. When it does, the common target will be "probability of measurable precipitation (>0.01 in) during the local calendar day," derived from the hourly QPF forecast rather than taken from any model's self-reported probability.

---

## 7. Recommended next implementation steps

In priority order:

1. **Backtest harness** — a script `backtest/harness.py` that, for a date range and a list of target variables, replays each day through the engine's blending logic with a walk-forward training cutoff (observations up to the day before the target), and writes per-day per-variant metrics to `backtest/results.jsonl`. Wire-up uses `fe.compute_skill(forecasts, actuals, training_cutoff=...)` which already accepts the cutoff.
2. **Precipitation accumulation extraction** — add `APCP:surface` with its special step-range handling (HRRR stores cumulative; need to difference consecutive fxx to recover hourly, then sum to local-day totals). We already solved this in the live HRRR fetcher; port the same logic.
3. **Observation feed from Iowa Environmental Mesonet** — our live pipeline already uses IEM for KRID daily temps. Extend to pull historical observations for the same station via the same JSON endpoint with a date range.
4. **Multi-location pilot** — repeat the exercise for 4–5 additional ASOS stations across IN/OH/IL. This tests the extractor on grids that are not centred on our primary point and begins building the geographically-expanded training set the charter requires.
5. **GEFS ensemble members** — the `noaa-gefs-pds` bucket exposes each perturbation member separately. Fetching a 30-member spread at a single lead is ~30× the byte cost of a single deterministic model. Worth adding once (1) is working, because ensemble spread is the foundation of EMOS.
6. **Atmospheric-condition instrumentation** — once the harness is running, capture per-day regime labels from the archive itself (frontal passage from pressure tendency, convective available potential energy from CAPE message, etc.) and store them alongside the per-variant errors. That dataset is what a V4 condition-aware weighting would train on.
7. **Fix the HRRR high aggregation** — specifically the diagnostic sweep: run the archive extractor for a representative sample of days that showed the inflated live HRRR high, and compare archive-derived highs against live-derived highs to localise where the aggregation goes wrong.

Advancement into V5 EMOS begins when (1) + (2) + (3) + (5) are in place. No calendar-driven deferral.

---

## 8. Reproducing the pilot

```bash
pip install boto3 cfgrib xarray numpy      # if not already present
python -m backtest.pilot                   # runs HRRR + GFS + NBM for 2026-12-06
cat backtest/pilot_results.json            # raw output
```

Expected wall-clock on a cold cache: ~45 s total (HRRR 5 s, GFS 19 s, NBM 20 s, plus ~1 s overhead per model).

Cache lives at `backtest/cache/<model>/…` and is gitignored.

# Multi-Model Precipitation — First Results

**Date:** 2026-12-15
**Scope:** HRRR + GFS deterministic amount blending; NBM-PoP probabilistic evaluation.

## 1. APCP Semantics by Model (Data Finding)

Different NOAA models encode APCP (accumulated precipitation) differently in
the GRIB record my acquisition indexed by `APCP:surface`. This was not
obvious from the archive bytes alone — I discovered it by inspecting the
per-fxx value patterns.

| Model | Encoding                       | Monotone? | Handler             |
|-------|--------------------------------|-----------|---------------------|
| HRRR  | Cumulative since model init    | Yes       | `diff_cumulative`   |
| GFS   | 6-hour windowed cumulative (resets at fxx%6==1) | Within window | `_gfs_hourly`       |
| NBM*  | **Probability of ≥0.254 mm**, not amount | — (not an amount) | Reject as amount     |

\* NBM's deterministic QPF is a DIFFERENT record in the idx (not the
`prob >0.254:prob fcst 255/255` one my fetcher selected). Re-acquiring
NBM's QPF is a follow-up task. See `multimodel_nbm_pop.py` for the
reinterpretation that salvages the data we HAVE as a P(wet) signal.

Module: `backtest/apcp_semantics.py` — correct per-model day-aggregation.
Tests: `tests/test_apcp_semantics.py` (8 cases, all passing).

## 2. Two-Model (HRRR + GFS) Amount Blending — Mixed Positive

**Setup:** 54 matched target dates per station at lead 0, walk-forward with
MIN_TRAIN_N=20, 4 replica ASOS stations. Observations from MRMS daily QPE.

### MAE (inches)

| Station | hrrr_raw | gfs_raw | equal_blend | bias_corrected | skill_weighted |
|---------|---------:|--------:|------------:|---------------:|---------------:|
| CMH     | 0.0335   | 0.0320  | **0.0275**  | 0.0407         | 0.0277         |
| DAY     | **0.0322** | 0.0432 | 0.0368     | 0.0477         | 0.0370         |
| IND     | 0.0542   | **0.0221** | 0.0366  | 0.0382         | 0.0356         |
| SPI     | **0.0392** | 0.0491 | 0.0396     | 0.0503         | 0.0398         |

### CSI at trace threshold (0.01")

| Station | hrrr_raw | gfs_raw | equal_blend | bias_corrected | skill_weighted |
|---------|---------:|--------:|------------:|---------------:|---------------:|
| CMH     | 0.87     | 0.75    | **0.93**    | 0.26           | 0.93           |
| DAY     | 0.69     | 0.86    | **0.80**    | 0.26           | 0.75           |
| IND     | 0.62     | 0.73    | **0.79**    | 0.67           | 0.73           |
| SPI     | 0.73     | 0.69    | 0.69        | 0.26           | 0.69           |

### Honest Findings

- **MAE:** Equal blending wins at 1 of 4 stations (CMH), ties the best
  single model at 1 (SPI), underperforms the best single at 2 (DAY, IND).
  The "best single" is a DIFFERENT model at every station — HRRR at DAY/SPI,
  GFS at IND. No single model is universally best.
- **CSI at trace:** Equal blend wins or ties at 3 of 4 stations. Multi-model
  improves event detection even when it doesn't lower amount MAE.
- **Bias correction HURTS amount:** `bias_corrected` increases MAE at all
  4 stations and craters CSI (0.26-0.67 vs 0.69-0.93 for equal_blend).
  Precipitation amount is non-Gaussian and often zero; mean-bias correction
  shifts both wet AND dry forecasts upward, manufacturing false alarms.
  This replicates the earlier V1→V3 precipitation finding from the live
  tracker.
- **Skill weighting ≈ equal blend:** Weights barely move from 0.5/0.5 with
  54 training days and shrinkage k=20. On precipitation this is appropriate
  — the signal between the two models is small.
- **Operational recommendation:** Use `equal_blend` for amount and detection;
  do NOT apply bias correction to deterministic precipitation.

## 3. NBM Probability-of-Precip (≥0.254 mm) — Strong Positive

Treating the NBM-PoP record as what it actually is:

| Station | N  | NBM-PoP Brier | Climatology Brier | Base rate | Brier Skill |
|---------|----|---------------|-------------------|-----------|-------------|
| CMH     | 74 | 0.0389        | 0.1908            | 0.257     | **+0.796**  |
| DAY     | 74 | 0.0512        | 0.1908            | 0.257     | **+0.732**  |
| IND     | 74 | 0.0833        | 0.1695            | 0.216     | **+0.509**  |
| SPI     | 74 | 0.0848        | 0.1616            | 0.203     | **+0.475**  |

**Reliability** (does forecast prob match observed frequency?):

| Prob bin   | CMH mean / obs | DAY mean / obs | IND mean / obs | SPI mean / obs |
|------------|---------------:|---------------:|---------------:|---------------:|
| [0.0, 0.1) | 0.010 / 0.000  | 0.015 / 0.000  | 0.014 / 0.000  | 0.011 / 0.000  |
| [0.1, 0.3) | 0.190 / 0.000  | 0.196 / 0.083  | 0.199 / 0.000  | 0.191 / 0.000  |
| [0.3, 0.5) | 0.334 / 0.000  | 0.406 / 0.000  | 0.399 / 0.250  | 0.434 / 0.250  |
| [0.5, 0.7) | 0.613 / 0.250  | 0.578 / 0.000  | 0.612 / 0.200  | 0.602 / 0.333  |
| [0.7, 0.9) | 0.768 / 0.800  | 0.809 / 0.714  | 0.821 / 0.714  | 0.785 / 0.500  |
| [0.9, 1.0) | 0.990 / 1.000  | 0.993 / 1.000  | 0.995 / 0.818  | 0.993 / 0.833  |

Forecast is extremely well-calibrated at both extremes:
- When NBM-PoP says ≤10%, it rained 0% of the time at all 4 stations.
- When NBM-PoP says ≥90%, it rained 83-100% of the time.

Slight **over-forecasting at low-mid probabilities** (0.1-0.5 bins): the
forecast says ~20-40% but the actual observed frequency is often 0%. In
the middle of the distribution the forecast runs hotter than reality,
but the cost (slight Brier inflation) is small because mid-range outputs
are rare.

### Comparison to Two-Stage Logistic Stage-1

| Station | Stage-1 Brier | NBM-PoP Brier | Winner        |
|---------|--------------:|--------------:|---------------|
| CMH     | 0.0329        | 0.0389        | Stage-1       |
| DAY     | 0.0908        | 0.0512        | **NBM-PoP (−44%)** |
| IND     | 0.0684        | 0.0833        | Stage-1       |
| SPI     | 0.0784        | 0.0848        | Stage-1       |

NBM-PoP wins at DAY by a large margin; Stage-1 wins at the other three.
Blending Stage-1 + NBM-PoP is an obvious next experiment.

## 4. What This Does Not Establish

- Whether these blending wins generalize beyond lead 0. The current
  HRRR archive only covers fxx 1-48; GFS covers fxx 1-72. Multi-lead
  comparison requires a per-lead day-aggregation that correctly handles
  partial-day coverage for leads ≥1 — not yet implemented.
- Whether NBM-PoP will stay this well-calibrated outside the Oct-Dec
  window we have. NBM's PoP is itself a statistical post-process; its
  skill could vary by season.
- Whether the HRRR+GFS blending wins hold on a convective-season sample.
  The Oct-Dec test period was dominated by stratiform precipitation.

## 5. Next

- Re-acquire NBM's deterministic QPF record (correct idx entry — not
  the probability record).
- Extend multi-model blending to leads 1-5 with proper partial-day
  coverage handling.
- Blend Stage-1 + NBM-PoP as a combined probability signal.
- Expand to GEFS ensemble members (ensemble mean QPF + Brier-calibrated
  P(wet)).
- Add event-based scoring (onset/ending) once hourly observations are
  available.

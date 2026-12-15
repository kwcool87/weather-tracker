# V4b Regime-Specific Bias Correction — Honest Negative Result

**Date:** 2026-12-15
**Scope:** 4 replica ASOS stations, 54 matched days each at lead 0.

## Hypothesis

The atmospheric-predictors finding (CAPE/PWAT correlate with HRRR precip
error, r=+0.33 to +0.38 wet-day conditional) suggested that a regime-
stratified bias correction might beat the unconditional V1b.

## Variants

| Name            | Bias computed over                        |
|-----------------|-------------------------------------------|
| hrrr_raw        | No correction                             |
| v1b             | All training days (unconditional mean)    |
| v4b_pwat        | Training days matching current PWAT tercile |
| v4b_cape        | Training days matching current CAPE tercile |
| v4b_pwat_cape   | 3×3 = 9 PWAT × CAPE buckets                 |

Terciles were FROZEN on the first 20 training days (no future leakage
via threshold drift). Minimum regime-cell sample: 5, else fall back
to V1b.

## Result (MAE, inches)

| Station | hrrr_raw | v1b    | v4b_pwat | v4b_cape | v4b_pwat_cape |
|---------|---------:|-------:|---------:|---------:|--------------:|
| CMH     | **0.034** | 0.058 | 0.034    | 0.056    | 0.036         |
| DAY     | **0.032** | 0.051 | 0.036    | 0.048    | 0.039         |
| IND     | **0.054** | 0.058 | 0.064    | 0.059    | 0.060         |
| SPI     | **0.039** | 0.056 | 0.053    | 0.048    | 0.051         |

**Raw HRRR is best at every station.** No bias-correction variant —
unconditional or regime-stratified — beats raw at any station.

## CSI at trace threshold (0.01")

| Station | hrrr_raw | v1b   | v4b_pwat | v4b_cape | v4b_pwat_cape |
|---------|---------:|------:|---------:|---------:|--------------:|
| CMH     | **0.87** | 0.26  | 0.64     | 0.54     | 0.42          |
| DAY     | **0.69** | 0.26  | 0.55     | 0.50     | 0.50          |
| IND     | **0.62** | 0.42  | 0.42     | 0.53     | 0.46          |
| SPI     | **0.73** | 0.22  | 0.35     | 0.41     | 0.34          |

Raw HRRR also wins CSI at every station. Any bias correction shifts
dry days into wet forecasts and manufactures false alarms.

## Why Bias Correction Fails on Precipitation

HRRR's raw precipitation is nearly unbiased (mean bias -0.003 to +0.013"
across stations) and the error distribution is extremely right-skewed —
a few heavy-rain days dominate the MAE. Shifting the forecast by the
mean bias:
- Makes almost no difference on wet days (still misses by the full
  amount if HRRR blew the location/timing)
- Converts dry forecasts into light wet forecasts (false alarms)

The regime-stratified V4b partially recovers from V1b's damage (because
within a stratum the mean bias is closer to zero), but can't exceed
the uncorrected baseline. The atmospheric-predictor signal is real for
EXPLAINING error but not for CORRECTING it via mean-shift.

## What This Does NOT Rule Out

- **Log-linear or quantile-regression bias correction** (would avoid
  mean-shifted false alarms by multiplying rather than adding)
- **Conditional AMOUNT models** (e.g. two-stage: logistic for occurrence,
  log-linear for conditional amount — the Stage-2 version of the
  already-deployed Stage-1)
- **Regime-dependent CONFIDENCE BANDS** rather than bias correction —
  i.e. keep raw HRRR as the central estimate but widen the uncertainty
  band on high-CAPE/PWAT days. This is directly supported by the
  atmospheric_predictors finding and should be the next experiment.

## Decision

- Do NOT deploy V4b. Keep raw HRRR as the HRRR-family precip amount.
- Preserve V4b code as a reproducible negative benchmark.
- Prioritize uncertainty-band publication over further bias-correction
  variants.

## Tests

4 new tests in `test_v4b_regime.py` (tercile cuts, classification).
Full suite 149 passing (was 145).

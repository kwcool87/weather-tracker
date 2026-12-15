# Atmospheric Predictors of Precipitation Forecast Error — Positive Result

**Date:** 2026-12-15
**Scope:** 4 replica ASOS stations (CMH, DAY, IND, SPI), 74 matched days
each at lead 0 (Oct-Dec 2026), forecast-time atmospheric predictors.

## Hypothesis

HRRR daily precipitation absolute error is not a constant — some
atmospheric regimes (convective instability, deep moisture) should
produce larger-than-average errors. If forecast-time atmospheric
variables (which are available at issuance) predict error, we can:
  - Produce per-day confidence bands from forecast-time variables
  - Potentially apply regime-specific bias corrections

## Features Tested

| Feature      | Source                        | Statistic         |
|--------------|-------------------------------|-------------------|
| cape_max     | HRRR CAPE_srf (J/kg)          | Daily max         |
| pwat_mean    | HRRR PWAT_atm (kg/m²)         | Daily mean        |
| wind_mean    | HRRR √(U²+V²) at 10m (m/s)    | Hourly mean       |
| dpt_mean     | HRRR DPT_2m (K, →°F)          | Daily mean        |

NOTE: TCDC_atm (total cloud cover) was NOT in the Oct-Dec acquisition
run. Add to a future acquisition and re-run.

## Pooled Pearson Correlations with Absolute Error

296 (station × target_date) rows total at lead 0.

| Feature     | Unconditional r | Wet-day-only r | Confounded? |
|-------------|----------------:|---------------:|-------------|
| cape_max    | **+0.429**      | **+0.332**     | Partial     |
| pwat_mean   | **+0.450**      | **+0.375**     | Partial     |
| wind_mean   | +0.327          | +0.004         | **YES — entirely wet/dry confound** |
| dpt_mean    | +0.337          | +0.354         | No          |

## Per-Station (Wet-Day Conditional)

| Station | N_wet | cape_max | pwat_mean | wind_mean | dpt_mean |
|---------|------:|---------:|----------:|----------:|---------:|
| CMH     | 19    | +0.600   | +0.575    | +0.353    | +0.586   |
| DAY     | 19    | +0.497   | +0.381    | -0.256    | +0.401   |
| IND     | 16    | +0.181   | +0.195    | +0.192    | +0.280   |
| SPI     | 15    | +0.072   | +0.389    | -0.300    | +0.201   |
| POOLED  | 69    | +0.332   | +0.375    | +0.004    | +0.354   |

## Interpretation

### Robust positive signals (hold up conditional on wet-day)

1. **CAPE (instability)** → higher CAPE forecasts predict larger forecast
   errors. Expected: unstable atmospheres = convective processes with
   smaller-scale, less predictable storms.

2. **PWAT (atmospheric moisture)** → higher PWAT predicts larger errors.
   More moisture = heavier rain = larger absolute amount errors.

3. **Dew point** → warmer/moister surface air predicts larger errors.
   Correlates strongly with PWAT and CAPE in warm-season regimes.

### Confounded signal (NOT a real predictor)

- **Wind speed** has r=+0.33 pooled but ONLY because wet days are
  windier on average. Conditional on wet-day, r=+0.00. Dropping wind
  from any downstream predictor stack.

### Weakest station

- SPI shows the weakest conditional signal (r=+0.07 to +0.39). Possibly
  because SPI's base rate is lowest (20.3% wet days) and has the fewest
  wet-day rows (15) — smaller sample, wider CI.

## Operational Implications

The ridge coefficient on standardized PWAT is +0.049" pooled — a 1-SD
increase in forecast PWAT (≈4 kg/m²) raises expected HRRR precip MAE
by ~0.05". That's larger than the mean error itself (0.041"), which
means atmospheric regime explains a meaningful share of the daily-error
variance.

### Next steps

1. **Confidence-band forecast product:** publish a per-day
   "expected error" from the fitted ridge, for downstream use
   (e.g. Cool Soil App uncertainty display).
2. **Regime-specific bias correction** (V4b): fit the bias within
   {low-CAPE, mid-CAPE, high-CAPE} strata. Note: the earlier V4
   conditional bias experiment tested cloud + season predictors
   and was null. Those predictors are weaker than CAPE/PWAT shown here.
3. **Add TCDC to future acquisition** so total cloud cover can be
   tested as a dry-day predictor.
4. **Precip event × atmospheric regime cross-tab**: which regimes have
   false alarms vs misses?

## Caveats

- 74 target dates per station over Oct-Dec 2026 — mostly stratiform,
  under-samples convective regimes. CAPE's effect could be stronger
  in May-August.
- Features are forecast-time, not observation-time — this is correct
  for operational use, but means we're looking at how well HRRR's
  atmospheric predictions explain its own precip errors, which has
  built-in inflation if HRRR's atmospheric variables are themselves
  biased.
- No multiple-comparisons adjustment — 4 features × 4 stations × 2
  conditions = 32 tested coefficients. By chance alone, some will
  look "significant" in a 65-day sample. CI tightening via
  block-bootstrap deferred.

## Status

Sufficient signal to justify Phase 4 regime-specific bias correction.
Not ready for operational deployment without:
- Larger sample (6+ months spanning convective and non-convective
  seasons)
- Block-bootstrap confidence intervals
- Separate held-out validation set

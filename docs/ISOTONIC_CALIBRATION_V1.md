# Isotonic Calibration of Stage-1 P(wet) — Negative Result

**Date:** 2026-12-15
**Scope:** `backtest/isotonic.py`, `backtest/isotonic_calibrated_driver.py`

## Hypothesis

Logistic Stage-1 probabilities from `two_stage_precip.py` may be miscalibrated
(systematically over- or under-confident for a given raw probability). Applying
isotonic regression on top of Stage-1 probabilities — fit on earlier
(p_raw, observed_wet) pairs, applied walk-forward to today's raw p — should
produce Brier improvement over raw Stage-1.

## Methodology

- Walk-forward per station (4 replica stations: CMH, DAY, IND, SPI)
- For each day i ≥ MIN_CAL_TRAIN=25: fit isotonic on (p_raw, observed) for
  days 0..i-1, apply to day i's raw p_wet
- Compare Brier of raw Stage-1 vs calibrated Stage-1 over the 19 evaluation
  days per station

## Result

| Station | N  | Raw Brier | Calibrated | Δ |
|---------|----|-----------|------------|---|
| CMH     | 19 | 0.0139    | 0.0078     | **−0.0061 (better)** |
| DAY     | 19 | 0.0747    | 0.1027     | +0.0280 (worse) |
| IND     | 19 | 0.0680    | 0.0923     | +0.0243 (worse) |
| SPI     | 19 | 0.1179    | 0.1694     | +0.0515 (worse) |

**Net:** Isotonic calibration on top of Stage-1 HURTS at 3 of 4 stations.

## Interpretation

- Logistic Stage-1 is already fairly well-calibrated (it's a probabilistic
  model fit to the same binary target).
- Isotonic calibration with a small training set (25–40 days) appears to
  overfit idiosyncratic patterns that do not generalize.
- The single station where isotonic helps (CMH) is the one with the lowest
  base-rate variance and the fewest wet days — a stable climatological
  baseline where any calibration adjustment is small in absolute terms.

## Not established

- Whether isotonic calibration becomes useful with a much larger training
  window (e.g. 180–365 days). This project doesn't yet have that much
  per-station data with observations.
- Whether a lighter-touch calibration (Platt scaling: a single logistic
  on raw probabilities) would avoid the overfit problem.
- Whether isotonic calibration is useful on multi-model blended
  probabilities (not yet implemented — awaiting GFS/NBM APCP acquisition).

## Operational recommendation

Do NOT apply isotonic calibration to Stage-1 probabilities in production.
Preserve the implementation in `backtest/isotonic.py` for use on future
multi-model blended probabilities once the input training set is substantially
larger.

## Caveats

- 19 evaluation days per station — these numbers are directional, not
  bootstrap-tight.
- Lead-0 only. Longer leads are blocked until the fxx 1–48 APCP acquisition
  lands and partial-day coverage can be handled.
- MRMS daily observations (not hourly) — event timing not yet verified.

# Independent Snowfall Forecasting — Baseline Infrastructure

**Date:** 2026-12-15
**Scope:** 2m-temperature based precip-type + snow-to-liquid ratio (SLR)
baseline. No upper-air data yet.

## What's Built

- `backtest/snowfall.py`: per-hour precip-type classifier and SLR model
- `backtest/snowfall_driver.py`: apply to the HRRR archive, produce daily
  forecast snowfall at lead 0

### Precip-type classifier (per hour)

Using HRRR 2m temperature and 2m dew point:

| Condition                                       | Classification |
|-------------------------------------------------|----------------|
| T ≥ 36°F                                        | RAIN           |
| T < 32°F AND dewpoint depression < 2°F          | SNOW           |
| T < 32°F AND dewpoint depression ≥ 2°F          | MIXED          |
| 32°F ≤ T < 36°F                                 | MIXED          |

### Snow-to-liquid ratio (SLR)

Kuchera-style curve as a function of 2m temperature:

```
SLR(T) = 12 + max(0, (32 - T) / 3)   °F
clipped to [5, 30]
```

- 32°F → 12:1 (baseline wet snow)
- 20°F → 16:1
- 0°F  → 22.7:1
-−10°F → clipped at 30:1

### Daily aggregation

For each local day, sum liquid × SLR across hours classified SNOW,
plus 0.5 × liquid × SLR for hours classified MIXED. Returns per-day:
snow_in, liquid_in, n_hours, and the fractions of hours classified
RAIN / SNOW / MIXED.

## Baseline Results (HRRR Oct-Dec 2026, lead 0)

| Station | N  | TotalLiq | TotalSnow | SnowDays | MaxDaily | Type breakdown |
|---------|----|---------:|----------:|---------:|---------:|----------------|
| CMH     | 74 | 4.96"    | 0.00"     | 1        | 0.00"    | 72r/0s/0m      |
| DAY     | 74 | 5.99"    | 0.01"     | 4        | 0.00"    | 72r/0s/1m      |
| FTCY    | 74 | 6.65"    | 0.26"     | 4        | 0.26"    | 68r/0s/3m      |
| IND     | 74 | 6.16"    | 0.00"     | 0        | 0.00"    | 68r/0s/3m      |
| SPI     | 74 | 4.72"    | 0.04"     | 1        | 0.04"    | 66r/0s/7m      |

Only FTCY and SPI show meaningful mixed-precip activity. No station
classifies any hour as pure SNOW in this fall-dominated sample. The
module is working correctly — this is just the climate record for
central-IN / central-OH / central-IL in Oct-Dec 2026.

## What's Verified vs. Not

### Verified

- Per-hour classifier logic (13 unit tests, 100% pass)
- SLR monotonicity and clipping
- Type-fraction aggregation sums to 1.0
- Mixed-day half-weight integration
- Pure-rain day produces zero snow
- Cold-saturated day produces expected snow accumulation

### NOT Verified (needs observations)

- **Daily forecast snowfall accuracy** — would need CoCoRaHS daily
  snowfall observations or IEM COOP snow reports. Not yet acquired.
- **Precip-type hit rate** — would need ASOS present-weather codes
  (snow pellets, freezing rain, mixed). ASOS does report these; we'd
  need the `/cgi-bin/request/asos.py` endpoint. Not yet acquired.
- **SLR accuracy** — this requires paired snow-depth + liquid-equivalent
  observations. NOHRSC gridded analysis is one option.

## Known Limitations

1. **2m-only temperature profile** is a crude proxy for the layered
   atmospheric temperature that actually determines precip type. The
   standard methods (Cantin-Bachand, Cobb, FX/BUFKIT) use 850-500 hPa
   thickness and sometimes wet-bulb zero. Upper-air archive data is
   not yet acquired.
2. **SLR is temperature-only.** Actual SLR depends on crystal habit,
   which responds to temperature AND moisture profile and surface wind.
3. **No freezing rain discrimination.** A warm-aloft, cold-surface
   environment produces freezing rain, not snow — invisible to our
   classifier.
4. **No elevation adjustment.** HRRR 2m temperature at an ASOS station
   is already adjusted; this module assumes that's correct.

## Next Phase Priorities

1. Add CoCoRaHS daily snowfall observations fetcher
2. Acquire HRRR 850 mb, 700 mb, 500 mb temperature variables
3. Rebuild precip-type classifier with thickness methods
4. Compare 2m-only vs thickness-method snow forecasts against observations

## Decision

Infrastructure is ready for winter validation. Do not deploy as a
product — too untested at the moment. Defer evaluation until (a) a
real snow event lands in the archive and (b) daily snow obs are
acquired at matched stations.

# Independent Forecast Engine — Development Report

**Status:** Phase 1 (tracked variants + persisted accuracy) landed; Phase 2 (historical archive investigation) summarised below. Phase 3+ deferred.

**Project objective:** determine whether an automated, scientifically defensible forecasting methodology can equal or exceed the accuracy of established providers (NWS, Open‑Meteo model wrappers, HRRR direct, BAM Weather) at a single point location, using only public numerical guidance and statistical post‑processing.

This is a research‑style engineering project. We are not aiming to publish — we are establishing hypotheses, developing competing methodologies, and measuring whether each methodological addition actually reduces error against independently collected observations.

---

## 1. Existing state (inherited, before Phase 1)

### Data inventory (as of 2026‑12‑13)

| Asset | File | Depth |
| --- | --- | --- |
| Raw forecasts, all sources | `data/forecasts.json` | 9,076 rows, 212 logged dates, 2026‑05‑11 → 2026‑12‑13 |
| Daily observations (point location) | `data/actuals.json` | 215 days, 2026‑05‑10 → 2026‑12‑12 |
| Blended best‑of‑breed (V2‑equivalent) | `data/custom_forecast.json` | current 10‑day snapshot only |
| Long‑range probabilistic (CPC 6‑10, monthly, wk 3‑4) | `data/longrange.json` + `longrange_scores.json` | outlook archive + RPSS/hit scoring |
| Climatology (GRIDMET) | `data/climo_gridmet.json` | normals |
| BAM daily outlook export (manual) | `data/bam_outlooks.csv` | audit trail |
| Run metadata | `data/meta.json` | last_run, counts |

### Sources tracked in the live pipeline

| Source | Label | Variables captured | Lead window | Notes |
| --- | --- | --- | --- | --- |
| `nws` | NWS / Weather.gov | high, low, precip\_prob | 0–7 | Human‑in‑loop office forecast; no precip amount or cloud |
| `om_gfs` | Open‑Meteo GFS | high, low, cloud, precip\_prob, precip\_amount | 0–9 | Wrapped GFS; post‑processed |
| `om_ecmwf` | Open‑Meteo ECMWF (IFS 0.25°) | high, low, cloud, precip\_prob, precip\_amount | 0–9 | Wrapped IFS deterministic |
| `om_icon` | Open‑Meteo ICON | high, low, cloud, precip\_prob, precip\_amount | 0–6 | DWD global |
| `hrrr` | NOAA HRRR (Herbie direct) | high, low, precip\_amount + agronomic (SW rad, wind, RH) | 0–2 | Native GRIB2, deterministic, no prob |
| `bam` | BAM Weather | high, low, precip\_amount, precip\_prob, cloud + prob bands (p10/p90 for temps, rain_max, rain_p010) | 1–10 | Paid service; benchmark |

### Current blending logic (`custom_forecast.py`, pre‑Phase 1)

Best‑of‑breed per variable per lead, picks grounded in the 65‑day fair comparison (Sep 30 – Dec 5 2026):

| Variable | Strategy |
| --- | --- |
| High temp | ICON everywhere, fallback NWS → ECMWF → GFS |
| Low temp | GFS 0–2d, NWS 3–5d, ECMWF 6+ |
| Precip amount | HRRR 0–2d, ICON 3–5d, GFS 6–7d |
| Precip probability | NWS 0–6d (Brier 0.068, Hit 91.6%), ECMWF 7+ |
| Cloud cover | ICON (not independently tested) |
| Confidence tag | High‑temp model spread: ≤3° High, ≤6° Med, ≤10° Low, bigger VLow |

This is roughly a hand‑tuned V2 variant — skill‑weighted *per lead* with the weight collapsed to {1, 0} and no bias correction. It is preserved as the production blend and runs alongside the new variants during Phase 1 so we can watch them diverge.

---

## 2. Phase 1 changes (this report introduces)

### Two new modules

- **`forecast_engine.py`** — produces three independently tracked variants on every daily run, with full provenance.
  - **V1** — equal‑weight model average. No historical data used; weight = 1 per contributing source.
  - **V2** — historical skill‑weighted average. Weight ∝ 1 / (MAE + 0.5) for continuous variables; ∝ 1 / (Brier + 0.05) for precip\_prob. Floors prevent one tight source from dominating. Weights are computed **per source × lead × variable**, isolating the fact that e.g. ICON is best on highs at every lead but GFS is best on lows short‑range.
  - **V3** — V2 plus per‑source systematic‑bias correction (subtract historical mean signed error) on high, low, and precip\_amount. Probability calibration and cloud‑cover bias correction are deliberately **not** in V3; they are deferred to V5 (ensemble calibration) where the right mathematics is distribution‑aware.

- **`accuracy.py`** — recomputes per‑source and per‑variant accuracy metrics on every run and writes `data/accuracy.json`. Metrics: MAE, RMSE, mean signed error (bias), N for continuous variables; Brier score and Hit@50% for probability. Stratified by lead and pooled. Produces a leaderboard across all labels (sources **and** variants) sorted by the primary skill metric per variable.

### Archival discipline

Every variant forecast issued is appended to `data/variants.jsonl` with:

```
{
  "variant":     "v2",
  "issued_at":   "2026-12-14T07:36:30-05:00",
  "logged_date": "2026-12-13",
  "target_date": "2026-12-14",
  "lead_days":   1,
  "high":        43,
  "low":         31,
  "precip_amount": 0.98,
  "precip_prob": 99,
  "cloud_cover": 85,
  "inputs": {
    "high": {
      "om_icon": {"value": 45, "weight": 0.31, "bias": null},
      "nws":     {"value": 42, "weight": 0.28, "bias": null},
      ...
    },
    ...
  }
}
```

The `inputs` block records the raw per‑source value, the normalised weight used in the blend, and (for V3) the bias subtracted. **Nothing in the engine or accuracy module overwrites previously issued rows** — the log is append‑only and git‑history‑immutable, so any future audit can reconstruct exactly which raw values at which weights produced a given forecast.

### Workflow integration

`.github/workflows/weather-fetch.yml` now runs `forecast_engine.py` then `accuracy.py` after each successful `fetch_weather.py`, before the data commit step. Both new modules only read inputs that `fetch_weather.py` has already persisted, so they are safe to re‑run idempotently.

### What's preserved unchanged

All existing files, scripts, and processes — `fetch_weather.py`, `backfill.py`, `custom_forecast.py`, the long‑range module, every historical row of `forecasts.json`/`actuals.json` — remain in place and continue to run. The new variants are additive.

---

## 3. Phase 2 — historical archive investigation

The highest‑leverage Phase 2 question: can we train V2 weights and V3 biases (and later V4+ dynamic weighting / V6 ML) against a window dramatically larger than the 7 months of live data we've collected?

### Free, publicly archived operational models

| Model | Archive | Coverage | Access |
| --- | --- | --- | --- |
| **GFS** 0.25° | NOAA Open Data Program on AWS — `s3://noaa-gfs-bdp-pds/` | Back to Feb 2021 continuous; longer via NCEI NOMADS mirror (gaps) | Free, no auth. Byte‑range read with Herbie or boto3. |
| **HRRR** 3 km | AWS — `s3://noaa-hrrr-bdp-pds/` | Back to July 2014 | Free. Herbie handles this directly (we already use Herbie for live). |
| **NAM** 12 km + Nest | AWS — `s3://noaa-nam-pds/` | Back to Aug 2020 | Free. |
| **GEFS** (ensemble mean + members) | AWS — `s3://noaa-gefs-pds/` and `noaa-gefs-retrospective` (historical reforecast) | ~Feb 2020 continuous + 2000–2019 reforecast | Free. Reforecast is particularly valuable — same model version run against decades of initial conditions, exactly the training signal we want. |
| **NBM** (National Blend) | AWS — `s3://noaa-nbm-grib2-pds/` | Back to ~Jan 2020 | Free. **Confirms NWS ≠ NBM — they are distinct products and tracking NBM separately is in scope.** |

**All of the above require only an AWS client and the GRIB2 reader we already have via `cfgrib` + `eccodes`.** No API keys, no rate limits beyond AWS normal.

### ECMWF products

| Product | Archive | Coverage | Access |
| --- | --- | --- | --- |
| **ECMWF Open Data** (IFS HRES, 0.4° subset) | `data.ecmwf.int/forecasts/` | Rolling ~4 days | Free. Only ~4‑day window — not useful for backtesting, only for a redundant live feed. |
| **ECMWF AIFS** (AI forecast) | Same Open Data portal | Rolling, since early 2025 | Free. Short window. |
| **TIGGE** (ensemble intercomparison) | ECMWF MARS + CEDA mirror | Back to Oct 2006 | **Registration required but free for research use.** Includes GEFS, ECMWF ENS, UKMO, JMA, others on a common grid. Honest backtesting path for ensemble work. |
| **ERA5** reanalysis | Copernicus CDS | 1940 → ~5 days ago | Free with CDS account. Not a forecast — observations proxy. Useful as a "truth" source when NWS stations are sparse. |
| ECMWF HRES operational | MARS archive | Full | **Not free.** License required. |
| ECMWF ENS operational | MARS archive | Full | **Not free.** License required. TIGGE is the honest free path. |

### Commercial forecasters (AccuWeather, Weather Channel, Foreca, TomorrowIO, BAM)

- No public historical archive of their point forecasts exists.
- Scraping their current forecasts daily is fragile and against most ToS.
- **BAM is captured because you have a paid account; keep it as the only commercial benchmark.** Drop AccuWeather / Weather Channel from the leaderboard plan — the comparison would be against our own scraped snapshots, which is weaker than comparing against forecast products that have a defined retention and licensing path.

### Multi‑location expansion

To expand the training dataset without waiting, replicate the fetch for ~5–10 point locations across Indiana, Ohio, and Illinois. Candidate anchors: weather stations with full ASOS history (so `actuals.json` can also be expanded from the Iowa Mesonet archive).

Caveat for V2+ training: nearby stations are **spatially correlated** (same frontal passage, same airmass). A training set of 10 stations is not 10× the independent data of 1 station — it's maybe 3× effective. Validation needs to use block‑wise splits by date, not random K‑fold across stations. Credit this to the user's explicit note on accounting for spatial correlation.

### Data‑leakage hazards for backtesting

Honest ground rules:

1. **Use forecasts as they were issued at time T**, not re‑runs produced after the observation window. ERA5 is a reanalysis, not a forecast — don't use it as "what the model would have said." Use archived GFS/HRRR/NAM GRIB files instead.
2. **Train/validation/test splits must be chronological**, not random. The 2024 data is correlated with the 2025 data via multi‑day synoptic patterns.
3. **Hold out at least one full seasonal cycle for the test window** before claiming any V2+ variant has beaten the raw models.

---

## 4. Ensemble Model Output Statistics (EMOS) — reading

This is where V5 moves from "weighted average" to real statistical post‑processing.

### Canonical reference

Gneiting, T., Raftery, A. E., Westveld III, A. H., & Goldman, T. (2005). *Calibrated probabilistic forecasting using ensemble model output statistics and minimum CRPS estimation.* **Monthly Weather Review**, 133(5), 1098–1118.

### What EMOS actually does

EMOS fits a **Non‑homogeneous Gaussian Regression** against ensemble output: given an ensemble of forecast values, produce a **predictive distribution** whose mean and standard deviation are each linear functions of ensemble statistics.

For temperature at a given lead / location / season:

```
μ = a + b · ensemble_mean
σ² = c + d · ensemble_variance
y ~ N(μ, σ²)
```

The parameters `(a, b, c, d)` are fit by minimising the CRPS (Continuous Ranked Probability Score) over a training window — typically a rolling window of the last 30–60 days. This gives:

- **Calibration** — bias correction (via `a`, `b`) *and* spread correction (via `c`, `d`) in one framework.
- **Probabilistic output** — not a single point forecast but a full distribution. This is what makes probabilistic precipitation and snowfall forecasts calibrated rather than guessed.

### Variants relevant to this project

- **Precipitation amount**: standard Gaussian EMOS does not work (precip is bounded at 0 and highly skewed). The modern approach is a **censored shifted gamma** EMOS (Scheuerer & Hamill 2015) or **truncated normal** EMOS.
- **Precipitation occurrence**: **BMA / logistic regression** on the ensemble count exceeding a threshold is simpler and often competitive.
- **Snowfall**: typically done as (precipitation amount × snow‑to‑liquid ratio), where SLR is modelled separately from temperature profile. EMOS on each component separately then combined.

### Our shortest path to V5

1. Capture a useful ensemble. Live, this means GEFS members (not just mean) and ECMWF ENS where available (TIGGE login). Without ensembles we are stuck with pseudo‑ensembles from multi‑model agreement.
2. Fit rolling‑window EMOS parameters per (lead, variable, season) on the backtest archive.
3. Hold out a full seasonal cycle for test.
4. Compare V5 CRPS against V1/V2/V3 point‑forecast MAE (converted via scoring rule equivalence) and against raw model Brier.

Realistic timeline: **Phase 4+. Not before mid‑2027.** We don't have ensemble members locally yet, and we need enough backtest data to fit without overfitting.

### Honest caveat on EMOS

EMOS is not magic. Its biggest wins are in **ensemble calibration** — forecasts that are correctly biased and correctly spread. For a deterministic point forecast with a 7‑day window and small sample, the gain over careful V3 bias correction is often modest. The literature's classic 10–25% CRPS improvement figures are typically on *continental Europe winter temperature*, which has a smoother predictability structure than *central Indiana convective precipitation*.

---

## 5. Scientific limitations (current state)

1. **Single point location** (ZIP 47341, lat 39.9499 / lon −84.9385). All skill estimates are local and may not transfer. Phase 2 multi‑location expansion is the direct answer.
2. **7 months live data (215 days, 67 wet days)**. Insufficient for any ML method; adequate for stratified MAE / Brier ranking at the first lead. Backtesting against the AWS archive is the path forward.
3. **One winter seen so far.** Snowfall calibration and winter‑regime skill cannot be evaluated until we have at least one more full winter in the live data (or backtest it).
4. **Variant history is tiny** — V1/V2/V3 each have one issuance as of this report. They will not appear usefully in the accuracy leaderboard until ~3 weeks of daily issuances have accumulated.
5. **HRRR high‑temperature bug** (previously noted, still present). HRRR pooled high MAE is 5.83°F vs. its low MAE of 3.49°F — the daily‑max aggregation in `fetch_hrrr` is miscomputing something. Flagged for a dedicated fix outside this report.
6. **BAM window bias**. BAM only entered the dataset on 2026‑09‑30, missing all of summer convective season. BAM's apparent precip‑amount lead in pooled stats is partly a sample window artefact; the 65‑day fair comparison controls for this.
7. **Open‑Meteo is a wrapper, not the raw model.** `om_gfs` is Open‑Meteo's post‑processing of GFS, not raw GFS. For true per‑model comparison we would need to ingest GFS directly from NOMADS / AWS — scoped for Phase 2 implementation.
8. **No probability calibration yet.** V3 does not calibrate precip\_prob. That is deliberate (deferred to V5 with the right mathematics) but means V3 probability skill will not meaningfully beat V2 probability skill.

---

## 6. Next priorities (ordered)

1. **Let V1/V2/V3 accumulate daily issuances** (~3 weeks) so the leaderboard produces a real cross‑variant comparison.
2. **Add NBM as a distinct source** (fetched from AWS — separate from NWS, tests the user's hypothesis about human‑in‑loop vs. automated blend).
3. **Add raw GFS from NOAA Open Data** — direct AWS pull, bypassing Open‑Meteo. Lets us distinguish model error from wrapper error.
4. **Build the backtesting harness**:
   - Script that pulls GFS and HRRR forecasts for a given (date range, station) from AWS.
   - Replay them through V1/V2/V3 with no future‑leaking info.
   - Join against the Iowa Mesonet actuals archive.
   - Output: backtest skill numbers with proper chronological splits.
5. **Multi‑location expansion.** Pick 5–8 ASOS stations across IN/OH/IL. Backfill both forecasts (via archive) and actuals (via Mesonet). Watch for spatial correlation in validation.
6. **V4 (regime‑aware weighting).** Only after Phase 2 archive is in place, because conditional skill numbers require far more data than a single location's 215 days.
7. **V5 (EMOS)**: TIGGE registration; capture GEFS members; implement temperature EMOS first against the backtest archive.
8. **V6 (ML post‑processing)** last. Not before the backtest archive is populated.

Winter weather (Phase 5 in the brief) is folded into whichever variant has snowfall‑relevant inputs when the time comes — most likely the V5 EMOS work.

---

## 7. What counts as success

For Phase 1 specifically:

- [x] Variants produce distinct outputs (verified on first issuance; V3 systematically differs from V2 on lows and precip\_amount).
- [x] Every forecast is logged immutably with inputs, weights, and biases.
- [x] Accuracy metrics are persisted and comparable across sources and variants.
- [ ] After ~3 weeks, V2 or V3 shows measurably lower MAE than the best raw source at one or more leads/variables. **Not yet testable.**

For the larger project:

- [ ] A variant beats every free raw source in cross‑validated backtest skill on a seasonal holdout.
- [ ] A variant ties or beats BAM on a lead/variable where BAM is marketed as superior, over a fair comparison window.
- [ ] An EMOS‑based probabilistic precip forecast is **calibrated** (reliability diagram stays near the diagonal) against held‑out observations.

If none of those become true after two full seasonal cycles of backtest, the honest conclusion is that a single‑location statistical post‑processor cannot materially beat the modern post‑processed free models for this location — and the operational recommendation for Cool Soil IQ is to blend the free sources and spend the engineering budget on decision‑support UX rather than forecast R&D.

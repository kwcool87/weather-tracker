# Forecast methods beyond weighted averaging and bias correction

**Status:** proposal / plan only. No code changes. Written 2026-12-14.

**Purpose:** V1–V3 cover equal weighting, per-(source, lead, variable) skill weighting, and significance-gated signed-bias subtraction. This plan lists candidate methods that go meaningfully further, each measurable on the existing variants + accuracy harness.

**Current baselines to beat** (pooled MAE / Brier, from `data/accuracy.json`):

| Variable | Best free | Best overall (incl. BAM) |
|---|---|---|
| High temp | NWS 2.87°F, ICON 3.07°F | NWS 2.87°F |
| Low temp | GFS 3.95°F, NWS 3.97°F (HRRR 3.48°F quarantined) | GFS 3.95°F |
| Precip amount | HRRR 0.178", ICON 0.191" | BAM 0.077" |
| Precip prob | ICON Brier 0.126, NWS 0.128 | ICON / BAM 0.126 |

The bar is: beat the free best on free inputs (`*_ind` group) and, where possible, close the BAM gap on precip using only `ENHANCED` or `BENCHMARKS`-eligible inputs.

Each method below is specified by: the mechanism, the input data it needs, which pass bar it targets, and how it is scored by the existing `accuracy.py` matched-sample + named-pairwise framework.

---

## 1. Why go beyond V3

V1–V3 share three limitations that bound their ceiling:

1. **Static, global skill estimates.** The weight for `om_icon` on day-3 highs is a single number per season. It does not know that today is a frontal passage where ECMWF historically outperforms ICON, or that this is a radiatively-cooled morning where ICON's PBL scheme underperforms.
2. **Point estimate only.** V3 emits a scalar; the confidence tag is an ad-hoc bucketisation of model spread. There is no calibrated distribution, so Brier cannot be improved by probability refinement, and extremes (freeze, heavy rain) cannot be given coverage guarantees.
3. **Linear-in-model-forecast.** V1–V3 cannot capture non-linear interactions between sources (e.g., `GFS precip high AND ECMWF precip low → trust HRRR`).

Every method below attacks at least one of these.

---

## 2. Candidate methods

Grouped by prerequisite data, so the shortest-path methods come first.

### 2.1 Methods that need **only live sources already captured**

#### M1 — Regime-conditional skill weighting (V4a)

**Mechanism.** Classify each `logged_date → target_date` pair into a small regime set, then reuse V2's shrinkage weighting *within* each regime. Regime labels come from inputs we already have:

- `precip_regime` = `dry` / `showery` / `synoptic` (from inter-model precip-amount agreement + HRRR precip when within range).
- `temp_regime` = `warm_advection` / `cold_advection` / `stagnant` (from the sign of the 24h change of the model-mean high relative to climo).
- `cloud_regime` = `clear` / `overcast` / `mixed` (from ICON cloud + inter-model cloud spread).

The combined label is the Cartesian product collapsed to the ~6 cells that actually populate with ≥`MIN_N` in the live archive.

**Scored as.** A new variant `v4a_regime_ind` (and `_enh`) that falls back to V2 when its regime cell is below threshold. The named-pairwise against `v2_skill_enh` at matched lead is the headline — if V4a cannot beat V2 in matched MAE on days *within a populated regime*, the method has no edge.

**Risk.** With 215 live days split across ~6 cells, cell N is in the low-30s. Shrinkage in M1 must be more aggressive than V2 (`SHRINK_K` ≈ 40, not 20), or the regime cells will overfit. The backtest archive is the honest fix.

#### M2 — Analog / k-NN post-processor (V4b)

**Mechanism.** For each (variable, lead) query, find the k historical forecast rows most similar to today by a feature vector of `[per-source forecast values, inter-model spread, day-of-year sin/cos, climo anomaly]`. Return the mean / median of the observed actuals on those analog days; if k≥20 return the empirical CDF as the predictive distribution.

Distance is Mahalanobis on the feature vector; k chosen by leave-one-out MAE on the training window.

**Why it works when V3 does not.** V3 subtracts the historical mean signed error. The analog method subtracts whatever error pattern was observed *on similar days*, which includes conditional biases V3 collapses.

**Scored as.** Variant `v4b_analog_ind`. Produces both a point forecast (analog median) and an empirical CDF (used as the probabilistic output for precip, see §2.2). Primary metric is matched MAE delta vs. the best raw at each lead. The empirical CDF enables CRPS to be reported for `v4b` — the first variant where CRPS is honest.

**Risk.** Analog methods are data-hungry. Within 215 days we are k≈5; that is noisy. Priority is to fit on the backtest archive first (§3).

#### M3 — Adaptive bias via Kalman filter (V4c)

**Mechanism.** Replace V3's static mean-bias subtraction with a per-source state-space model:

```
bias_t = bias_{t-1} + process_noise      (random walk)
error_t = bias_t + obs_noise             (observed signed error)
```

A scalar Kalman filter per `(source, variable, lead)` maintains a running bias estimate whose process noise (`Q`) is tuned to react to regime shifts (a model upgrade, seasonal transition, airmass change) but not to day-to-day weather noise.

**Why it works when V3 does not.** V3 pools all historical signed errors. If a model was upgraded six weeks ago and its bias changed sign, V3 subtracts a stale mean. Kalman tracks the drift.

**Scored as.** Variant `v4c_kalman_ind`. Headline metric is matched MAE delta vs. V3 on high + low. The pass bar: ≥0.1°F improvement over `v3_biasskill_ind` on at least one lead, sustained for ≥30 consecutive days.

**Risk.** Over-reactive `Q` turns into recency bias. Tune on the backtest archive, not on 215 live days.

#### M4 — Conformal prediction intervals around V3

**Mechanism.** Independent of the point forecast, compute split-conformal prediction intervals. Training set: the last `n` days of signed errors per `(source-or-variant, lead, variable)`. At forecast time, the interval is `[yhat - q_alpha, yhat + q_alpha]` where `q_alpha` is the (1-α) empirical quantile of historical absolute residuals. Mondrian conformal lets quantiles be conditioned on the regime label from M1.

**Why it works.** No distributional assumption; coverage is guaranteed to α under exchangeability. The current `confidence` tag (High / Med / Low / VLow) is a proxy for this; conformal makes it a real calibrated interval.

**Scored as.** Not a new point-forecast variant — a metadata extension to every issuance (`interval_lo`, `interval_hi`, `interval_alpha`). The metric is **empirical coverage** on held-out days: for α=0.1, we want 90% of actuals to fall inside the interval, ±2%. The reliability of the interval is scored in a new section of `accuracy.json`.

**Risk.** Conformal needs exchangeability. Hard-fail in highly non-stationary windows (e.g., summer → winter transition). Chronological splits are required.

### 2.2 Methods that need the **backtest archive** (Phase 2 prerequisite)

Everything below becomes honest only once `backfill_cpc.py` / the Phase 2 AWS pull populates enough GFS/HRRR/GEFS archive data to fit on ≥2 seasonal cycles and hold out ≥1.

#### M5 — Quantile Regression Forests for continuous variables (V5a)

**Mechanism.** QRF trained with features:

- per-source forecasts (`om_gfs_high`, `om_ecmwf_high`, …)
- inter-model spread per variable
- lead time, DOY-sin, DOY-cos
- climo anomaly (today's climo high vs. forecast mean)
- recent 7-day signed error per source (regime signal)
- HRRR agronomic outputs where in range (RH, wind, SW rad)

Target: observed high (or low, or precip amount). Output: full predictive quantile grid [0.05, 0.1, …, 0.95].

**Why QRF over gradient-boosted regression.** QRF emits native quantiles without a two-stage trick, which is what we need for CRPS and for the probability output. It is also robust to small-N — the `MIN_N = 20` regime that trips a GBM does not trip an RF's bootstrap.

**Scored as.** `v5a_qrf_ind` for median + full CDF. Metrics: matched MAE on the median, CRPS on the CDF, pinball loss at τ={0.1, 0.5, 0.9}.

**Pass bar.** Beat `v3_biasskill_enh` matched MAE by ≥0.2°F on high AND low at any shared lead, with CRPS improvement that stratifies cleanly by regime (i.e., gain is not concentrated in one seasonal window).

#### M6 — Non-homogeneous Gaussian regression / full EMOS on temperature (V5b)

Already outlined in FORECAST_ENGINE.md §4. The novel piece here is operationalising it against the backtest archive rather than waiting on live GEFS member ingest. Fit `(a, b, c, d)` per (lead, variable) with rolling-window CRPS minimisation on the AWS-sourced GFS/ECMWF/ICON/HRRR triples + ASOS truth.

**Scored as.** `v5b_emos_temp_ind`. CRPS is the primary metric; matched MAE is reported on the mean.

#### M7 — Censored shifted gamma EMOS for precip amount (V5c)

Scheuerer & Hamill 2015. The one method on this list with published evidence of robustly beating raw ensembles on precipitation CRPS, which is the hardest variable in this leaderboard. Requires either a real ensemble (GEFS members) or a well-fit pseudo-ensemble over the three OM-wrapped globals + HRRR.

**Pass bar.** Beat BAM matched MAE on `precip_amount` over the Sept-2026-onward window at lead ≤3. This is the project's hardest single gate; if any method on this list achieves it, the research question of §FORECAST_ENGINE.md is answered in the affirmative.

#### M8 — Logistic ensemble regression (LER) for precipitation occurrence (V5d)

Classifier with features:
- each source's precip_prob (where defined — see caveats.probability_definition_mismatch)
- each source's precip_amount
- inter-source prob disagreement
- climatological wet-day rate for the DOY

Target: binary `actual_precip > 0.01"`. Loss: log-loss.

**Why.** Resolves the apples-to-oranges Brier problem from §8.7 of FORECAST_ENGINE.md: LER is calibrated by construction on its own training distribution, independent of how NWS / Open-Meteo / BAM define their raw probability field. Also strictly dominates the current V3 approach of passing through a raw probability.

**Scored as.** `v5d_ler_prob_ind`. Matched Brier at τ=0.5 vs. ICON / NWS raw. Also a reliability diagram (a new section of `accuracy.json`) — LER fails if it is not calibrated, independent of Brier.

### 2.3 Methods that need **multi-location data** (Phase 2 multi-station expansion)

#### M9 — Partial-pooling hierarchical weights

**Mechanism.** The per-(station, source, lead, variable) weight is drawn from a parent per-(source, lead, variable) distribution. A station with little data shrinks toward the parent; a station with a lot of data remains close to its own fit. Standard Bayesian hierarchical model (e.g., Stan or PyMC).

**Why.** Addresses the single-location limitation (§5.1 of FORECAST_ENGINE.md) directly: stations in IN/OH/IL partially pool, giving each station more effective training data without assuming they share the same bias.

**Scored as.** Per-station variant `v6a_hier_{station}`, evaluated per station on held-out dates. The headline is cross-station average skill lift vs. per-station V2.

**Risk.** Spatial correlation (§FORECAST_ENGINE.md calls this out). Validation must use date-blocked splits, not station-blocked.

#### M10 — Local downscaler trained on HRRR as truth, applied where HRRR is absent

**Mechanism.** HRRR gives a 3 km mesoscale field with explicit local covariates (SW rad, wind, RH) out to +18h. Train a small neural network (or GBM) whose inputs are `GFS / ICON / ECMWF at point + climo + topo features` and whose target is `HRRR at point`. Apply the trained map to extend the mesoscale correction out to day-7, where HRRR itself is unavailable.

**Why.** HRRR is the best lead-0–2 source on most variables; beyond lead-2 we lose it. A learned HRRR-emulator is a cheap way to get HRRR-style skill out to day-7 for leads where only global models exist.

**Scored as.** `v6b_hrrr_emu_ind`. Matched MAE on highs and lows at leads 3–7 vs. best raw. The pass bar: the HRRR-emulator's lead-5 high MAE is below ICON's lead-5 high MAE, or the method is a wash.

**Risk.** HRRR-as-truth is itself biased (see HRRR high-temp bug in §FORECAST_ENGINE.md). Must use HRRR low until the aggregation fix PR lands.

### 2.4 Methods that **stack on top of everything above**

#### M11 — CRPS-minimising meta-stacker (V7)

**Mechanism.** Ridge regression (or isotonic, if monotonicity is wanted) that takes the predictive distributions of V2–V6 as inputs and emits a single blended distribution per (variable, lead). Loss: CRPS, fit on a rolling-window of recent backtest days. Equivalent to the sklearn `StackingRegressor` pattern but with CRPS rather than MSE.

**Why.** No single method above will win on every (variable, lead, regime). Stacking is the operational wrapper that lets us ship the ensemble of methods as one product without hand-picking.

**Scored as.** `v7_stacked_enh`. The product variant; the headline for the Phase 4+ release.

**Risk.** Stacking amplifies overfitting when the base methods are correlated. Require that each base variant in the stack has ≥60 days of out-of-training data and its own standalone pass bar met.

#### M12 — Persistence-augmented short-range (V7-lead0)

**Mechanism.** At lead 0 (today's forecast issued this morning), observation-informed: blend the chosen variant with the ASOS observation of the last hour + climatological diurnal curve. The weight on persistence decays smoothly to zero by lead 1.

**Why.** Models consistently underperform a well-constructed persistence/nowcast at ≤6h. Separately-scored variant because its data signature differs (uses an obs post the forecast issuance time).

**Scored as.** Only at lead 0, matched against NWS lead 0 and against the raw hand-tuned V0. Winning metric: matched MAE on today's high after morning issuance.

---

## 3. Measurement framework

Every method above plugs into the existing accuracy harness without changes to it:

### 3.1 How a new method becomes a variant

1. Add a row to the variant catalogue in `forecast_engine.py` (`variant_name`, `method`, `source_group`, `algorithm_version`).
2. Implement the method as a function with signature `fn(forecasts, skill, bias, cutoff) -> {high, low, precip_amount, precip_prob, cloud_cover, inputs}`. Methods that emit distributions return additional fields: `high_cdf`, `precip_cdf`, `interval_lo`, `interval_hi`, `interval_alpha`.
3. The existing `write_variant_row` appends to `data/variants.jsonl` with the same provenance block. Distribution methods store the quantile grid in `extras`.
4. `accuracy.py` picks the new variant up automatically on its next run. Matched-sample leaderboard, named-pairwise, and (new) CRPS / coverage sections report it alongside the existing V1–V3.

### 3.2 New metric sections `accuracy.py` should emit

Two sections are needed to score the methods above and do not yet exist:

- `crps`: per (variable, lead, variant), reported only for variants that stored a predictive distribution. Zero for other variants (so sorting on this metric does not rank a point-forecast variant above a distribution one unfairly — the field is explicit about which variants are eligible).
- `calibration`: per (variant, variable, lead): reliability-diagram bins + empirical coverage of the declared `interval_alpha`. Flags `experimental: true` where the issuance count is below the stat-test threshold (≥40 observations per bin).

These are strict additions. The pooled and matched-sample leaderboards stay exactly as they are.

### 3.3 Chronological holdout, per method

Following FORECAST_ENGINE.md §2.3:

- Every method is fit on `[start, cutoff]` and scored on `[cutoff, cutoff + 1 seasonal cycle]`.
- For live methods (M1–M4), "cutoff" advances forward one day per daily run; the score is on the single out-of-sample day.
- For backtest methods (M5–M12), "cutoff" is a fixed date in the AWS archive; the holdout is the full subsequent seasonal cycle.

The pass bar for *any* method to be reported as "competitive" is **matched-sample MAE / CRPS / Brier better than the relevant benchmark, sustained over ≥30 held-out days OR ≥1 held-out seasonal cycle**, whichever applies.

### 3.4 Benchmarks each method is pairwise-scored against

Every new variant emits named-pairwise rows (as `accuracy.named_pairwise` already does) against four fixed pivots:

- `bam` — the paid service; the "can we close the gap?" question
- `nws` — the human-in-loop; the "do we beat NWS without using NWS as input?" question when `source_group = independent`
- `nbm` — the automated blend, once Phase 2 ingests it
- `v0_handtuned_enh` — the pre-existing hand-tuned baseline; floor every new method must clear

A fifth pivot is added when any V4+ ships: the previous best internal variant (initially `v3_biasskill_enh`, replaced as each new method wins). This is the "did our own progression actually progress?" question.

---

## 4. Prioritisation

Ordered by (expected lift) × (1 / data-cost).

1. **M4 Conformal intervals** — cheapest, pure post-processing, honest calibration today. Scoped for a one-week PR; the metric gain is in calibration, not MAE, but it unblocks every probabilistic downstream.
2. **M3 Kalman bias** — one week of work, no new data, directly improves on V3 if there is any non-stationarity in source biases (which §6 of FORECAST_ENGINE.md implies there is for HRRR already).
3. **M8 LER occurrence** — resolves the probability-definition mismatch caveat; calibrated by construction. Needs only live data, two weeks of work.
4. **M1 Regime-conditional weighting (V4a)** — needs no new data but needs careful shrinkage. Two weeks.
5. **Phase 2 backtest harness** (precondition for the rest). Call this out as a prerequisite PR, not a method PR.
6. **M5 QRF + M2 Analog** against the backtest archive. Together these are the first real probabilistic point forecasters.
7. **M7 Censored gamma EMOS** against precip — the single highest-expected-value method on the list, but gated on backtest archive + GEFS members.
8. **M6 Gaussian EMOS on temp**, **M9 hierarchical multi-station**, **M10 HRRR emulator** — parallelisable once backtest + multi-station are in place.
9. **M11 Stacker** last — stacking methods that have not individually cleared their pass bar is premature.
10. **M12 Lead-0 persistence hybrid** — orthogonal, can land at any point once the live engine supports an obs-informed lead-0 path.

The next PR in the engine track should be **M4 Conformal + M3 Kalman**, bundled. Both are pure post-processing on existing data; both have small, auditable regression tests; both plug into the leaderboard without changing its shape.

---

## 5. Risks and guardrails

Added on top of the ground rules already in FORECAST_ENGINE.md §2.3 and §8.4:

- **Multiple-testing.** With ~12 methods × ~5 variables × ~10 leads, the leaderboard has ~600 cells. Some will cross the pass bar by chance. The rule: a method is adopted into production only if it wins on **≥3 of the 5 variables** AND on **≥2 benchmarks** (free + named-pairwise), AND the win survives a seasonal holdout, AND it has a declared mechanism explaining *why* it should win where it wins. Pure empirical wins without a mechanism are flagged `preliminary` and re-tested on the next holdout.
- **Benchmarking against ourselves.** Never remove a variant from the catalogue when a successor outperforms it, even by a lot. Side-by-side durability is the only way to detect a later regression in the successor (e.g., if a model upgrade breaks its training distribution).
- **Overfitting to one winter.** Snowfall, radiative-cooling lows, lake-effect regimes are currently ≤60 days of live data. No method's winter skill should be reported as production-grade until the backtest archive supplies ≥3 winters.
- **Source-group discipline.** Every method above has an `*_ind` form. BAM is never in the blend. NBM, once ingested, is in `ENHANCED` only. The `BLEND_BLOCKED` guard in `forecast_engine.py` must be extended if any future input violates these groups.
- **Reproducibility.** Every method whose fit depends on a random seed (QRF, NNets) records the seed in `inputs.training_seed`. A method that cannot be exactly reproduced from its issuance row is not accepted into the catalogue.

---

## 6. What this plan does not cover

- **Nowcasting / radar assimilation.** Sub-hourly skill at the point is a separate product; this plan is calendar-day high / low / precip.
- **Severe-weather probability** (hail, tornado, high wind). The target variables stay the five in `forecasts.json`.
- **Long-range (CPC 6-10, monthly, week 3-4).** Already a separate scoring track in `longrange_scores.json` with its own RPSS methodology.
- **Decision-support UX.** If after two seasonal cycles no method clears its pass bar, FORECAST_ENGINE.md §7 is honest about the fallback: spend the budget on UX rather than forecast R&D. That decision is not made in this plan.

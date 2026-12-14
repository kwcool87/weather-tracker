# Conditional bias correction — first experiment, honest negative result

**Engine version:** `forecast_engine/1.3.0`.
**Dataset:** full existing live record, 216 actuals (2026-05-10 → 2026-12-13). Still the exploratory population; untouched geographic / historical sets are preserved for final validation (see §7).

The research question: *can we exploit the fact that model errors depend on identifiable physical atmospheric conditions, by replacing the sample-mean bias correction with a ridge regression of signed error on predictors available at issuance?*

**Short answer from 7 months at a single location: no measurable gain yet.** V4 is statistically indistinguishable from V3 and V1b on this dataset. The experiment was constructed carefully, the result is real, and the appropriate response is to report the negative finding and plan the next experiment, not to tune V4 until it looks better on the development set.

---

## 1. What V4 does

For every `(source, lead, variable)` in the training window (observations up to the issuance's `training_cutoff`), fit a ridge regression:

  signed_error = β₀ + β_cloud · cloud + β_sin · sin(2π·doy/365.25) + β_cos · cos(2π·doy/365.25)

where `cloud` is the source's own forecast cloud cover scaled to [0, 1] (missing → 0.5 prior), and `doy` is the day-of-year of the target date. Ridge λ = 1.0, intercept un-penalised, requires at least 60 training samples before fitting (otherwise `cond_bias_beta` stays `None` and V4 falls back to the gated mean bias — exactly V3's behaviour).

At forecast time the per-source conditional bias is `β · [1, cloud_now, sin_now, cos_now]` and is subtracted from the raw forecast before the skill-weighted blend. Weight structure is identical to V2/V3 (inverse-error with shrinkage + prior).

All fitting is done per `(source, lead, variable)` on data strictly preceding the issuance — the same walk-forward cutoff the rest of the engine uses. There is no path by which V4 can see post-issuance observations.

Predictors were deliberately minimal and physically motivated:
- **Cloud cover** because clear nights have more radiational cooling, and most NWP models under-cool on clear nights, so cloud forecast should modulate the low-temperature warm bias.
- **Season (sin/cos of day-of-year)** because biases typically flip sign between winter and summer and the canonical fix is cyclical encoding.

Larger predictor sets (dew point, wind, pressure tendency, precipitable water, model disagreement, forecast-run cycle hour) were NOT fit here — those require either extra fetches or access to other sources' forecasts in the blend, and the goal of this first experiment is to see whether the minimum viable predictor set shows signal before investing in the larger one.

---

## 2. Finding — V4 is statistically indistinguishable from V3 and V1b

Matched-sample head-to-head over 175+ matched days per lead, 95 % block-bootstrap CIs (7-day blocks, 1000 resamples, seed `20261214`):

### Low temperature (where unconditional bias correction was the big win)

| Lead | V3 − V4 MAE | 95 % CI | V1b − V4 MAE | 95 % CI |
|---:|---:|:---:|---:|:---:|
| 0 | +0.043 | straddles 0 | +0.086 | straddles 0 |
| 1 | −0.054 | straddles 0 | −0.016 | straddles 0 |
| 2 | −0.011 | straddles 0 | −0.098 | straddles 0 |
| 3 | −0.028 | straddles 0 | −0.017 | straddles 0 |
| 4 | +0.040 | straddles 0 | +0.023 | straddles 0 |
| 5 | −0.063 | straddles 0 | −0.086 | straddles 0 |

**No lead shows a bootstrap-significant V4 advantage over V3 or V1b, nor a significant V4 loss.** The conditional ridge has learned ~nothing beyond the sample mean.

### High temperature

Same story — differences are 0.01 to 0.10 °F in either direction, all CIs straddle zero.

### Precipitation amount

V3/V4 differ by ≤ 0.016" at every lead, none significant. V4 inherits the known precip-bias-correction failure from V3 unchanged.

### V4 vs raw numerical sources (where V3 already wins)

V4 still beats every raw numerical source on low temperature on matched samples, bootstrap-significant at every available lead:

- vs HRRR:  −2.77 to −0.99 °F
- vs GFS:   −0.76 to −1.39 °F

Not because of the conditional correction — because V4 inherits V3's unconditional bias correction as a fallback when the ridge produces an estimate very close to the mean. In other words, V4 ≈ V3 in effect.

---

## 3. Why the hypothesis isn't supported here (and what that doesn't mean)

What a *negative result* actually says, carefully:

- It says the (cloud-forecast, day-of-year) ridge did not detect a statistically distinguishable signal above unconditional bias on this specific exploratory dataset.
- It does **not** prove conditional bias correction is useless. "Not significantly different" is not proof of equivalence — see §5.

Plausible explanations the next experiment should address:

1. **Predictor set too small.** Cloud forecast + season may already be captured by the model's own forecast of the variable (which is what we're correcting). Other candidates — dew point, pressure tendency, snow cover, 10-m wind, precipitable water, ensemble spread — are not yet in `forecasts.json` and would require fetching additional GRIB messages.
2. **Ridge shrinks the real signal.** λ = 1.0 is a reasonable default but we didn't cross-validate λ. At typical training sizes of 150–400 rows per `(source, lead, variable)` the shrinkage might be large relative to a modest true effect.
3. **Cloud forecast doesn't vary enough.** If most days the various sources forecast similar cloud (20–80 %), there is limited spread in the predictor and the slope estimate is noisy.
4. **Seasonal signal already absorbed by the model.** NWP models have their own climatologies baked in. The *residual* signed error may genuinely not have a strong seasonal component.
5. **Signal that exists only at a few leads.** We fit one ridge per `(source, lead, variable)` which keeps each fit sample-starved. Pooling across leads is a legitimate next move (adding `lead` as a predictor rather than stratifier).

---

## 4. Multiple-comparison acknowledgment

~40 named pairwise comparisons are now run in `matched_compare.py`, plus a much larger grid of variant-vs-raw. The directive explicitly requests "account for multiple comparisons when making confirmatory statistical claims." Position:

- **The V1→V1b and bias-correction-vs-skill-weighting findings in the previous iteration were so large relative to their CIs** (differences of 1+ °F, CIs ±0.3 °F) **that they remain significant under tight Bonferroni correction.** Nothing in this PR changes that.
- **The V4-vs-everything non-findings are quantitatively small** (≤ 0.10 °F differences on 175+ paired days) **and would remain non-significant under any multiple-comparison adjustment.** The qualitative story doesn't depend on which correction we apply.
- Formal correction (e.g., Benjamini–Hochberg FDR across the ~40-comparison family) is deferred to a dedicated statistical-review PR rather than inlined piecemeal.

---

## 5. Non-significant ≠ equivalent

The directive specifically calls this out and it's worth highlighting:

> "Do not interpret a nonsignificant difference as proof of equivalence."

The V4 ≈ V3 finding means **we cannot distinguish them on this dataset**, not that they are equal. If the true conditional-bias advantage is, say, +0.08 °F — smaller than the roughly ±0.25 °F half-width of these CIs — our test would not detect it, but it would still matter in aggregate at scale. Preserving V4 in the issued-variant catalogue, continuing to log it, and re-testing on the held-out geographic set is the scientifically defensible move; dropping V4 because a single-location, 7-month test couldn't distinguish it would be premature.

---

## 6. Operational implication

**None directly.** The operational recommendations from the previous iteration stand:

| Variable | Operational variant |
|---|---|
| Low temperature | V1b_equalbias_ind |
| High temperature | V3_biasskill_enh |
| Precipitation amount | V1_equal_ind |
| Precipitation probability | ICON raw / V2 (experimental) |

V4 is issued alongside the others in `data/variants.jsonl` so it accumulates its own live-issuance history. If the held-out geographic replication gives it a signal we don't see here, we'll know.

---

## 7. Exploratory vs holdout — explicit

The directive: *"Treat the existing seven-month dataset as a development and exploratory research population. Preserve untouched historical and geographic datasets for final validation."*

Classification as of this PR:

| Dataset | Status | Role |
|---|---|---|
| `data/forecasts.json` + `data/actuals.json` (May–Dec 2026, FTCY only) | **Exploratory** | All variant design, all head-to-head development. Freely used here. |
| Multi-location AWS archive (foundations in `backtest/archive_fetch.py` and `backtest/multi_point.py`) | **Holdout** | Not yet acquired beyond the 1-day pilot. Final validation runs here. |
| GEFS ensemble members | **Not acquired** | Required for V5 EMOS. |
| Pre-2026-05 historical archive | **Not acquired** | A legitimate pre-registration target: we could acquire 2024–early 2026 and treat it as a strictly held-out test. |

The appropriate scientific move is to STOP iterating variants on the exploratory set until the holdout is populated, so the exploratory set doesn't become a repeat optimisation target. That's the subtext of the next-priorities list below.

---

## 8. What's in this PR

- `conditional_bias.py` — new module. `compute_predictors`, `fit_ridge` (closed-form numpy, intercept un-penalised), `apply_conditional_bias`.
- `forecast_engine.py` — engine 1.3.0. `compute_skill` now fits a ridge per `(source, lead, variable)` when training samples ≥ `MIN_COND_N = 60`; returns `cond_bias_beta`, `cond_feature_names`, `cond_n` fields. New method `skill_condbias` in `blend_sources` with a graceful fallback to gated mean bias when the ridge wasn't fit. New variants `v4_condbias_ind` / `v4_condbias_enh`. `blend_sources` signature now accepts `source_rows` for predictor access; production and backtest callers updated.
- `backtest/harness.py` — `BACKTEST_VARIANTS` extended; `source_rows` plumbed through.
- `backtest/matched_compare.py` — four new V4-centric named pairs: V3 vs V4, V1b vs V4, independent vs enhanced, V4 vs raws.
- `tests/test_conditional_bias.py` — 8 new tests: ridge recovers a known linear relationship on synthetic data, degenerate cases return None, `compute_skill` populates `cond_bias_beta` iff N ≥ MIN_COND_N, slope on synthetic bias-proportional-to-cloud is clearly positive, V4 is in the catalogue.

39 regression tests, all passing.

---

## 9. Next priorities (updated by findings)

1. **Stop iterating on the exploratory set.** Acquire the holdout (multi-location AWS archive at the four replica ASOS stations, 2024 onward if we want a pre-registered pre-2026 window). Mechanics exist; it's a long fetch.
2. **Enrich the predictor set.** Fetching dew point (`DPT:2 m above ground`), 10 m wind (`UGRD`/`VGRD`), total column precipitable water (`PWAT:entire atmosphere`), and 500 mb heights (`HGT:500 mb`) from the GFS/HRRR archives is straightforward with the existing byte-range mechanics — then re-fit V4 with those included.
3. **Rolling training windows.** V2r30/60/90 and V3r30/60/90 compared against expanding. One-flag change to `compute_skill`. Cheap experiment.
4. **GEFS ensemble members.** Required for V5 EMOS. The precip-amount bias-correction failure documented earlier makes this the single highest-expected-value variant we haven't built.
5. **HRRR lead-0 low aggregation sweep.** Still outstanding from the previous findings.
6. **Multiple-comparison correction formally.** When the holdout set is verified, run one final confirmatory suite with BH FDR at 5 % on the complete pair family.

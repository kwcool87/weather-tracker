# Rolling-window training — first experiment, second negative result

**Engine version:** `forecast_engine/1.3.0`.
**Dataset:** full existing live record, 216 actuals (2026-05-10 → 2026-12-13). Still exploratory.

Research question (from the directive):

> Implement rolling 30-, 60-, and 90-day calibration windows and compare them against expanding-window calibration.

**Short answer from 7 months at a single location: rolling windows do not convincingly beat the expanding window.** 5 of 54 pairwise bootstrap tests are "significant" at 95 %, which is roughly what we'd expect by chance under a multiple-comparisons view (~2.7 false positives expected). The qualitative story is a draw.

---

## 1. What was tested

Six new variants: V1b (equal weight + mean bias correction, our best-performing low-temp blend) with 30-, 60-, and 90-day rolling training windows, in both independent and enhanced groups.

Mechanics: `compute_skill(..., training_window_days=N)` filters training observations to those with `target_date ≥ (training_cutoff − N days)`. Everything else about the blend is identical to V1b-expanding — same bias-correction math, same shrinkage, same per-source gating.

Each issuance recomputes a separate skill table per window value (caching ensures `compute_skill` runs at most 4 times per issuance day — one each for None/30/60/90). Walk-forward cutoff unchanged.

---

## 2. Finding — rolling vs expanding is a draw

Matched-sample, 95 % block-bootstrap CI, same 7-day block structure as before.

### V1b expanding vs V1b-rolling on **low temperature** (independent group)

| Lead | V1b vs V1b-r30 | V1b vs V1b-r60 | V1b vs V1b-r90 |
|---:|:---:|:---:|:---:|
| 0 | +0.000 | +0.019 | +0.024 |
| 1 | −0.015 | −0.039 | +0.015 |
| 2 | −0.083 | **−0.068*** | −0.005 |
| 3 | **+0.070*** | +0.000 | +0.010 |
| 4 | +0.015 | −0.010 | +0.005 |
| 5 | −0.025 | **−0.090*** | **−0.040*** |

(Negative = rolling window beats expanding.)

### High temperature (ind)

| Lead | r30 | r60 | r90 |
|---:|:---:|:---:|:---:|
| 0 | +0.020 | +0.015 | −0.015 |
| 1 | +0.020 | −0.010 | +0.010 |
| 2 | −0.064 | −0.054 | +0.015 |
| 3 | −0.030 | −0.005 | −0.015 |
| 4 | −0.020 | +0.000 | −0.030 |
| 5 | **−0.131*** | +0.000 | −0.010 |

### Precipitation amount (ind)

All 18 comparisons have |Δ| ≤ 0.011" and none are bootstrap-significant. Rolling windows produce no detectable change on precipitation, which is consistent with the broader finding that any bias correction (any window) is a net loss on precipitation.

---

## 3. What the 5 "significant" results mean

Out of 54 tests (3 variables × 6 leads × 3 window sizes, comparing V1b against V1b-rN):

| Variable | Lead | Window | Direction | Δ MAE |
|---|---:|:---:|---|---:|
| Low | 2 | r60 | r60 better | 0.068°F |
| Low | 3 | r30 | expanding better | 0.070°F |
| Low | 5 | r60 | r60 better | 0.090°F |
| Low | 5 | r90 | r90 better | 0.040°F |
| High | 5 | r30 | r30 better | 0.131°F |

At α = 0.05 uncorrected on 54 tests, we would expect **~2.7 false positives by chance**. Observing 5 is only ~0.9σ above expected — this is consistent with noise. Under a tight Bonferroni correction (α/54 = 0.000926, roughly ±2.6 SE instead of ±1.96 SE), **none of the five would remain significant**. The qualitative story is a draw.

The one direction-consistent pattern worth noting: three of the five sig results point to the **r60 window helping on low temperature at later leads (2 and 5)**. That's a hint, not evidence. If future data confirmed it we'd have an effect size of ~0.07 °F, which is ~5 % of V1b's current low-temp MAE at those leads.

---

## 4. Why rolling windows didn't help on this dataset

Candidate reasons:

1. **Biases may be genuinely stable over 7 months.** If the model's low-temp bias is +3 °F in May and +3 °F in December, trimming away May data doesn't change the correction. Only if the bias *drifts* does a recent window help.
2. **Seven months spans only one full seasonal cycle.** A rolling window's benefit should show up when the window straddles a regime transition (e.g., winter-cooling bias ≠ summer-cooling bias). We have ~2 of these transitions in the data.
3. **Daily samples at a single location.** r30 means ~20 real-weather-regime events, not 30 independent observations. At these effective sample sizes the variance of the bias estimate dominates whatever drift signal exists.
4. **The bias-correction floor itself is low.** V1b's low-temp MAE is already 1.3–2.4 °F; the scope for improvement from choosing a better training window is correspondingly small.

---

## 5. Non-significant ≠ equivalent (again)

Per the directive — we cannot claim rolling windows and expanding windows are equivalent. We can only claim that on this specific dataset we did not detect a difference large enough to rule out chance. All six rolling variants (r30/60/90 × ind/enh) remain in the backtest catalogue and continue to accumulate live-issuance history. If the eventual geographic-holdout replication shows a signal that was invisible here, we'll know.

---

## 6. Operational implication

**None.** Keep V1b-expanding as the recommended operational low-temp variant. No evidence to promote or demote any rolling alternative.

---

## 7. What's in this PR

- `forecast_engine.py` — `compute_skill` now accepts `training_window_days` (optional int). None = expanding (unchanged), int N = rolling N days.
- `backtest/harness.py` — `BACKTEST_VARIANTS` now 4-tuples `(name, method, group, window)`. Six V1b-rolling variants added. Skill-table cache per window keeps compute_skill at most 4 calls per issuance day.
- `backtest/matched_compare.py` — 7 new rolling-vs-expanding named pairs.
- 39 regression tests pass unchanged.

---

## 8. Updated list of what we've tested on the exploratory set

| Experiment | Result |
|---|---|
| V1 vs V2 (skill weighting) | Marginal win for skill, +0.02–0.16 °F on low temp. All sig. |
| V1 vs V1b (bias correction) | **Huge** win for bias, +1.07–1.51 °F on low temp. All sig. |
| V1b vs V3 (skill on top of bias) | Not sig on most leads. |
| V3 vs V3m (mean vs median bias) | V3m **wins on precip** by 0.03–0.07", all sig. Draw on temperature. |
| V3 vs V4 (unconditional vs conditional bias) | **Draw** — no sig. |
| V1b vs V4 | **Draw**. |
| V1b vs V1b-rN (expanding vs rolling) | **Draw** — 5/54 sig, consistent with chance. |

Three "wins" (V1b over V1, V3m over V3 on precip) and three "draws" (V3 vs V4, V1b vs V4, V1b vs V1b-rN). All draws are documented negative results, not failure-to-test.

The big remaining swings in expected value sit with (a) adding richer predictors to V4, (b) acquiring GEFS members for V5 EMOS, (c) running the full catalogue against a geographic holdout. In that order.

---

## 9. Next priorities

1. **Richer V4 predictors.** Dew point, 10 m wind, surface pressure, total column precipitable water — all available in GFS/HRRR archive messages, needs one more pass of `backtest/multi_point.py`.
2. **Historical acquisition** at the four replica ASOS stations for 60–90 days of hold-out data; replay the full catalogue there to produce the *first* numbers on untouched data.
3. **GEFS ensemble members** — unchanged priority; needed for V5 EMOS.
4. **Two-stage precipitation forecasting** (occurrence × conditional accumulation) — directly motivated by the precip-amount bias-correction failure.
5. **HRRR lead-0 low-temp aggregation diagnostic sweep.**
6. **Formal multiple-comparison framework** once the holdout exists, applied to one confirmatory pass.

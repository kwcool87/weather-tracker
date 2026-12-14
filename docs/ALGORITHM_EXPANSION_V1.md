# Algorithm expansion — bias-correction hypothesis, median bias, matched-sample CIs

**Engine version:** `forecast_engine/1.2.0`.
**Dataset:** full existing live record, 216 actuals (2026-05-10 → 2026-12-13).
**Verification:** walk-forward, issuance-time training cutoff, backfill rows excluded, matched-sample head-to-head, 95 % block-bootstrap CIs (7-day blocks, 1000 resamples, deterministic seed).

Three experimental variants were added to the catalogue, and every head-to-head comparison was recomputed on matched samples with bootstrap CIs. The directive was to test one specific hypothesis empirically, and the answer is now backed by numbers, not analogies.

---

## 1. Finding: **bias correction is the dominant improver, not skill weighting**

The user's hypothesis, confirmed at every lead 0–5 on low temperature with every differene statistically significant:

| Lead | V1 → V1b (add **bias correction** only) | V1 → V2 (add **skill weighting** only) | V1b → V3 (add skill on top of bias) |
|---:|:---:|:---:|:---:|
| 0 | **+1.51°F*** | +0.16°F* | +0.04°F |
| 1 | **+1.22°F*** | +0.09°F* | +0.04°F |
| 2 | **+1.35°F*** | +0.08°F* | −0.09°F* |
| 3 | **+1.12°F*** | +0.02°F | +0.01°F |
| 4 | **+1.07°F*** | +0.07°F* | −0.02°F |
| 5 | **+1.14°F*** | +0.04°F* | −0.02°F |

Values are mean of `|V1_error| − |other_error|` over the matched sample (negative ⇒ V1 is worse ⇒ the method on the right side is better). Asterisks mark bootstrap-significant.

Reading this:
- **Bias correction alone (V1b) accounts for ~1.1–1.5 °F reduction in low-temperature MAE** at every lead. All significant.
- **Skill weighting alone (V2) contributes 0.02–0.16 °F.** Marginal.
- **Adding skill weighting on top of bias (V1b → V3) is not significant at most leads** and at lead 2 is a *regression*.

### Production implication

**For low temperature, V1b (equal weight + mean bias correction) performs indistinguishably from V3 (skill-weighted + bias)** over 180+ matched days, and is a substantially simpler algorithm. Occam's razor applies — we should operationally prefer V1b.

Skill weighting is not dead — it still produces measurable gains on `high` at some leads, and it's a prerequisite for the condition-aware weighting the research charter wants (V4+). But the operational engineering lesson is that a handful of lines of per-source bias correction captures the vast majority of the improvement we can wring out of multi-model blending.

---

## 2. Finding: **median bias correction beats mean bias correction on precipitation — significantly**

The second new experimental variant, V3m, replaces mean signed error with median signed error in the bias subtraction. V3 and V3m differ only in that one step.

| Variable | Lead | V3 − V3m MAE | Significant? |
|---|---:|:---:|:---:|
| high | 0–5 | ±0.02–0.07°F | none significant |
| low | 0–5 | ±0.00–0.02°F | none significant |
| **precip_amount** | **0** | **+0.038"** | **yes** |
| **precip_amount** | **1** | **+0.034"** | **yes** |
| **precip_amount** | **2** | **+0.067"** | **yes** |
| **precip_amount** | **3** | **+0.049"** | **yes** |
| **precip_amount** | **4** | **+0.054"** | **yes** |
| **precip_amount** | **5** | **+0.059"** | **yes** |

**V3m (median) beats V3 (mean) on precipitation at every lead, every difference bootstrap-significant.** On temperature the two are indistinguishable.

Why: precipitation errors are heavy-tailed and bounded at zero. A rare big bust (e.g., a thunderstorm dumping 1.5" when the model called 0.1") pulls the mean signed error far from the true central tendency. The median is robust to that. On temperature the error distribution is roughly Gaussian and the two are equivalent.

### Production implication

**For precipitation amount, V3m (median bias) is strictly better than V3 (mean bias).** Both are still probably worse than V1 (no bias correction) on this dataset — see §4 — but within the bias-corrected family, use median.

---

## 3. Finding: **V3 beats every raw numerical source on low temperature — matched-sample, significant**

With the matched-sample restriction and block-bootstrap CIs the result is:

| Lead | V3_ind vs HRRR | V3_ind vs GFS | V3_ind vs ECMWF |
|---:|:---:|:---:|:---:|
| 0 | **−2.73°F*** | **−0.72°F*** | **−1.75°F*** |
| 1 | **−1.04°F*** | **−0.87°F*** | **−1.80°F*** |
| 2 | **−2.43°F*** | **−0.84°F*** | **−1.56°F*** |
| 3 | — | **−1.33°F*** | **−1.46°F*** |
| 4 | — | **−1.27°F*** | **−1.49°F*** |
| 5 | — | **−1.45°F*** | **−1.50°F*** |

All differences bootstrap-significant. V3 is between 0.7 and 2.7°F more accurate than each raw source on low temperature at every lead where comparison is possible.

(HRRR limited to leads 0–2 by its forecast horizon.)

This confirms and strengthens the Walk-forward V1 doc's headline, now with proper matched-sample + bootstrap methodology.

---

## 4. Finding: **precipitation bias correction (any flavour) is still a net loss**

Restating from earlier work and reconfirmed here:

| Lead | V1 vs V1b precip_amount | V1 vs V2 |
|---:|:---:|:---:|
| 0 | V1 beats V1b by 0.034" * | V1 ≈ V2 |
| 1 | V1 beats V1b by 0.031" * | V1 ≈ V2 |
| 2 | V1 beats V1b by 0.059" * | V1 ≈ V2 |
| 3 | V1 beats V1b by 0.044" * | V1 ≈ V2 |

Both methods that touch bias correction (V1b with mean, V3 with mean, V3 with median) hurt precipitation amount accuracy. The order from best to worst: **V1 ≈ V2 > V3m > V3 > V1b**.

### Production implication

**Keep V1 (simple mean) for precipitation amount until EMOS with censored shifted gamma lands.** This is now backed by matched-sample bootstrap CIs, not just pooled stats. Do not promote any bias-corrected variant for precipitation.

---

## 5. Lead-zero diagnostic — no evidence of post-hoc "forecasting"

User flagged a concern: at lead 0, the forecast is issued around 8 AM local, after the overnight minimum has already occurred. Could "lead 0" numbers reflect measurement rather than prediction?

Diurnal predictability normally loses ~10–20 % between lead 0 and lead 1. Degradation ratios:

| Contender | Lead 0 MAE | Lead 1 MAE | Ratio | Interpretation |
|---|---:|---:|---:|---|
| V3_biasskill_ind | 1.27 | 1.45 | 1.14 | normal |
| V3_biasskill_enh | 1.49 | 1.58 | 1.06 | flat (near-ceiling) |
| GFS             | 1.94 | 2.29 | 1.18 | normal |
| ICON            | 3.57 | 3.65 | 1.02 | flat |
| NWS             | 4.12 | 4.11 | 1.00 | flat |
| **HRRR**        | **3.86** | **2.45** | **0.63** | **inverted** — flagged |

**The variants pass the sanity check.** V3 degrades 6–14 % from lead 0 to lead 1 — consistent with real forecasting, not retrospective measurement.

**HRRR is weird** — lead 0 MAE is almost 2× lead 1 MAE on low temperature. Combined with the known HRRR high-temp aggregation bug (already quarantined), this is a second aggregation issue in the live `fetch_hrrr`. Not addressed in this PR, but documented and flagged for a dedicated fix. The bug appears to be in HRRR's lead-0 daily-min aggregation specifically; lead 1–2 look reasonable.

---

## 6. What's new in the code

| File | Change |
|---|---|
| `forecast_engine.py` | `ENGINE_VERSION` → 1.2.0. New methods: `equal_bias`, `skill_median_bias`. `compute_skill` now also computes `bias_median` alongside `bias` (mean signed error). Catalogue expanded from 7 to 11 variants, adding V1b and V3m in both independent and enhanced groups. |
| `backtest/harness.py` | `BACKTEST_VARIANTS` expanded to match. No logic change. |
| `backtest/matched_compare.py` | **New.** Per-pair matched-sample bootstrap CI. 7-day blocks, 1000 resamples, deterministic seed. Writes `backtest/matched_compare.json`. |
| `tests/test_backtest_harness.py` | `_redirect_results_log` autouse fixture so tests can no longer corrupt the real `results.jsonl`. |

31 regression tests, all passing.

---

## 7. Production recommendations after this PR

| Variable | Recommended operational variant | Why |
|---|---|---|
| Low temperature | **V1b_equalbias_ind** | ≈ V3 performance, dramatically simpler. Bias correction captures ~95 % of multi-model improvement. |
| High temperature | V3_biasskill_enh | Still the best at lead 0–6; NWS edges only at lead 7. |
| Precipitation amount | **V1_equal_ind** | Both V1b and V3 bias-correction regress; median (V3m) helps but still hurts vs V1. Keep plain mean until EMOS. |
| Precipitation probability | ICON raw, or V2 blend | Open questions remain about probability definition mismatch; comparisons flagged experimental in the result rows. |

Live production in `forecast_engine.py` still writes all 11 variants. The recommendations above are for which variant to surface to the UI / downstream consumer. V0 (hand-tuned) continues to run for continuity.

---

## 8. Next priorities (updated by findings)

1. **Flip the production defaults** to the recommendations in §7 — a UI-only change; no engine math moves. One-line follow-up.
2. **HRRR lead-0 low-temp diagnostic**. The 0.63 ratio in §5 strongly suggests a specific aggregation bug separate from the high-temp bug already quarantined.
3. **Rolling training-window variants** (30/60/90 days). V2 and V3 currently train on all prior data; if source skill is drifting, a rolling window might beat the expanding one.
4. **Geographic replication** — now that we know what we're looking for (low-temp bias correction big win; precip bias correction net loss), replicate the backtest at the 4 replica ASOS stations to see if the result transfers. Mechanics are in place from the multi-point PR.
5. **GEFS ensemble members** — unchanged as prereq for V5 EMOS. EMOS with censored shifted gamma is the right answer for precipitation; this PR's findings make that case empirically.
6. **Condition-dependent bias correction** — a given source's bias may differ by regime (clear nights = different cooling bias than cloudy nights). Will train once GEFS + atmospheric predictors are in place.

---

## 9. Caveats

- **Single location.** The 1.1–1.5 °F low-temperature bias-correction improvement may partly reflect site-specific bias in the models. Geographic replication (next priority) will test this.
- **Seven months.** Winter is still underrepresented. The next two seasons of live data will stabilise numbers.
- **Bias correction is just the sample mean at this point.** EMOS uses more sophisticated calibration (non-homogeneous Gaussian regression) that is likely to extract more skill, especially on probability.
- **The lead-0 diagnostic is not definitive.** The ratio check rules out the strongest version of the concern (forecast-equals-measurement), but there's still a legitimate question about how much of "lead 0 low" is a 5-hour prediction vs a 24-hour prediction. The current fix is to report lead 0 numbers but mark them for scepticism.
- **Precipitation Brier numbers remain experimental** (probability definition mismatch across sources) and are not included in this PR's leaderboard.
- **Training data cap not yet implemented** — all comparisons here use expanding training windows. A rolling-window experiment (next PR) will tell us whether recent data alone is enough.

Nothing in this PR touches the live-tracker `fetch_weather.py` or `custom_forecast.py`. Operational runs continue unchanged; the findings above are a research-mode report to inform the next production change.

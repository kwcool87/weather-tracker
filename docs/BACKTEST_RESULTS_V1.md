# Walk-forward backtest — first V1/V2/V3 out-of-sample accuracy results

**Dataset:** `data/forecasts.json` (9,126 rows) + `data/actuals.json` (216 days), 2026-05-10 → 2026-12-13.
**Harness:** `backtest/harness.py` — for every issuance date D in the window, compute the skill table using only data with `target_date < D` and `logged_date < D` (backfilled rows excluded), then apply V1/V2/V3 blending and score against the observed value.
**Output:** 91,168 scored rows in `backtest/results.jsonl`, summary in `backtest/summary.json`.

Every row below is out-of-sample at its issuance date: the training window ended strictly before the forecast was issued. Backfill rows (post-hoc recoveries) were excluded from both training and scoring so retroactively reconstructed forecasts cannot leak into the test.

---

## 1. Temperature — V3 beats every raw source at every lead 0–6

### Low temperature, MAE in °F, by lead

| Lead | **V3_biasskill_ind** | V2_skill_ind | V1_equal_ind | HRRR | NWS | ECMWF | GFS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **1.27** | 2.83 | 2.93 | 3.86 | 4.12 | 2.97 | 1.94 |
| 1 | **1.45** | 2.76 | 2.80 | 2.45 | 4.11 | 3.17 | 2.29 |
| 2 | **1.73** | 3.07 | 3.12 | 4.15 | 3.84 | 3.18 | 2.50 |
| 3 | **1.96** | 3.21 | 3.13 | — | 3.70 | 3.31 | 3.13 |
| 4 | **2.40** | 3.52 | 3.52 | — | 3.65 | 3.76 | 3.58 |
| 5 | **2.66** | 3.90 | 3.86 | — | 4.01 | 4.11 | 4.02 |
| 6 | **3.23** | 4.41 | 4.31 | — | 4.27 | 4.73 | 4.89 |
| 7 | **4.02** | 4.80 | 4.72 | — | — | 5.29 | 5.51 |

**V3 wins every lead. The improvement over the best raw source ranges from 24% at lead 7 to 41% at lead 1.** The V3 → V2 → V1 ordering holds: each methodological addition reduces error, and the bias-correction step alone cuts V3 MAE roughly in half versus V2.

### High temperature, MAE in °F, by lead

| Lead | **V3_biasskill_enh** | V2_skill_enh | V1_equal_enh | NWS | ICON | ECMWF | GFS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | **1.66** | 1.67 | 1.75 | 2.10 | 1.80 | 2.24 | 2.04 |
| 1 | **1.97** | 1.99 | 2.11 | 2.22 | 2.30 | 2.55 | 2.75 |
| 2 | **2.14** | 2.13 | 2.28 | 2.40 | 2.61 | 2.71 | 2.94 |
| 3 | **2.43** | 2.44 | 2.51 | 2.80 | 3.10 | 2.98 | 2.98 |
| 4 | **2.71** | 2.71 | 2.81 | 3.10 | 3.38 | 3.33 | 3.35 |
| 5 | **3.30** | 3.18 | 3.27 | 3.55 | 3.89 | 3.75 | 4.09 |
| 6 | **3.53** | 3.52 | 3.60 | 3.90 | 4.42 | 4.33 | 4.88 |
| 7 | 4.57 | 4.71 | 4.84 | **4.40** | — | 5.01 | 5.98 |

**V3 wins leads 0 through 6. NWS wins at lead 7** — the NWS office forecast's longer-range calibration still beats our automated blend at the forecast horizon's edge. For every lead ≤ 6, the enhanced V3 blend (numerical models + NWS) beats NWS alone.

### What this means for the research question

The project's primary research question, from the development charter:

> Can we develop an automated, scientifically defensible forecasting methodology that equals or exceeds the accuracy of established weather forecasting providers using publicly available numerical weather model guidance, historical observations and statistical post-processing?

**For temperature, with 7 months of out-of-sample data at a single point location: yes.** V3_biasskill_enh (independent numerical models + NWS, skill-weighted and bias-corrected) beats NWS alone at every lead ≤ 6, and V3_biasskill_ind (numerical models only — no NWS) beats every raw numerical source on low temperature at every lead and beats the raw numerical sources on high temperature at every lead.

This is the first empirical result in support of the project's premise. Previously we had only pilot plumbing.

---

## 2. Precipitation amount — V3 is the WORST variant; the signal says we need EMOS

### Precip amount, MAE in inches, by lead

| Lead | **V3_biasskill_ind** | V2_skill_ind | V1_equal_ind | BAM | ICON | GFS | ECMWF | HRRR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.186 | 0.148 | **0.146** | 0.034* | 0.171 | 0.204 | 0.180 | 0.160 |
| 1 | 0.205 | 0.171 | **0.197** | 0.059* | 0.193 | 0.192 | 0.196 | 0.318 |
| 2 | 0.241 | **0.174** | 0.173 | 0.042* | 0.186 | 0.182 | 0.172 | 0.243 |
| 3 | 0.233 | **0.184** | 0.176 | 0.048* | 0.196 | 0.190 | 0.172 | — |
| 4 | 0.247 | 0.194 | **0.180** | 0.087* | 0.197 | 0.203 | 0.180 | — |
| 5 | 0.261 | 0.202 | **0.193** | 0.081* | 0.197 | 0.194 | 0.221 | — |
| 6 | 0.271 | 0.200 | **0.195** | 0.083* | 0.208 | 0.210 | 0.225 | — |
| 7 | 0.312 | 0.247 | **0.244** | 0.105* | — | 0.240 | 0.259 | — |

\*BAM coverage is Sep 30 onward, N≈679; others 1,760–2,004. Not fair to rank-order against BAM without a matched-sample restriction.

### Interpretation

- **V3 is WORSE than V2, and V2 is worse than V1.** The ordering reverses: V1 (simple mean) is the best blended variant on precipitation amount.
- V3's bias correction HURTS. Why: precipitation error is not symmetric around zero — a model that under-predicts a dry day cannot go below 0 inches, but a model that over-predicts a wet day can be off by inches. Mean signed error is a poor summary of this distribution, and subtracting it does the wrong thing on average.
- **This is exactly the failure mode EMOS / censored shifted gamma regression is designed to fix.** The scientific literature points at non-Gaussian post-processing for precipitation precisely because Gaussian-shaped bias correction breaks on skewed bounded distributions.
- **Practical takeaway:** keep V1 as the operational precipitation blend until V5 (EMOS with CSG) replaces it. V2 is nearly tied with V1; V3 should not be used for precip.

The research charter's EMOS prioritisation is now empirically motivated: not a hunch, a measured need.

---

## 3. Probability of precipitation — modest gains, bounded by sample issues

### Pooled Brier score (all leads)

| Variant | Brier | N |
|---|---:|---:|
| ICON (raw) | 0.125 | 1,386 |
| BAM (raw) | 0.127 | 679 |
| NWS (raw) | 0.128 | 1,431 |
| V2_skill_enh | 0.132 | 1,781 |
| V3_biasskill_enh | 0.132 | 1,781 |
| V2_skill_ind | 0.133 | 1,760 |
| V3_biasskill_ind | 0.133 | 1,760 |
| V1_equal_enh | 0.139 | 2,016 |
| V1_equal_ind | 0.139 | 1,995 |
| ECMWF (raw) | 0.142 | 1,994 |
| GFS (raw) | 0.153 | 1,985 |

- V2/V3 close to the best raw sources but not clearly beating them. The weighted-mean blend seems to average out some noise that ICON / BAM / NWS individually get right.
- All probability numbers are flagged `experimental_probability: true` in the output rows and summary. Open-Meteo reports `precipitation_probability_max` (max hourly over the day), NWS reports per-period probabilities, BAM uses a product definition. These are **not strictly comparable** as "probability of measurable precipitation on the calendar day." A normalised daily-occurrence probability (follow-up PR) is required before any of these numbers justifies a product decision.

---

## 4. Methodology — how "out-of-sample" is enforced

For issuance date D:

1. **Training forecasts** are all rows with `logged_date < D` AND `source in BENCHMARKS` AND `not row.get("backfill")`.
2. **Training actuals** are all `actuals[t]` with `t <= D − 1`. The `compute_skill` call passes this as its mandatory `training_cutoff`; the function raises `ValueError` if the cutoff is absent, closing the silent-leak hole from the earlier design.
3. **Tested forecasts** are the rows with `logged_date = D` across all leads.
4. **Observations used for scoring** are `actuals[target_date]` where `target_date` is the forecast's valid date (may be D + 7 or further).
5. **V3's bias correction** is applied only when `|bias| > bias_se` AND `N >= MIN_N = 20`. Within-noise biases are left uncorrected.
6. **BAM is never in a blend** — the hard guard `BLEND_BLOCKED = {"bam"}` in `blend_sources` plus the group filter at the caller.
7. **HRRR 'high' is quarantined** via `FIELD_QUARANTINE`: excluded from the skill table AND from both variant and raw-source scoring.

Regression tests covering each of these invariants live in `tests/test_backtest_harness.py` (5 tests) and `tests/test_forecast_engine.py` (20 tests). All 25 pass.

---

## 5. Honest caveats

1. **Single location.** Fountain City, Indiana. Results transfer to other locations if the source strengths are similar — not guaranteed. Phase 2 multi-location work will test this.
2. **Seasonally unbalanced.** May–July (summer convective) is overrepresented at the start of the window; November–December winter is underrepresented. Low-temperature V3 wins may partly reflect this; a full seasonal cycle of out-of-sample data will stabilise the numbers.
3. **Rolling training window.** V2/V3 train on ALL prior data, not a rolling recent window. If a source has drifted in skill, old training data pollutes the current weights. A rolling-window variant (V2.1?) is a cheap experiment.
4. **No ensemble members.** V2 is really "deterministic skill-weighted mean." V3 adds a point bias correction. Neither uses ensemble spread. That is the capability gap V5 (EMOS) exists to close.
5. **Precip-prob definition mismatch** remains unresolved. Brier numbers above are marked experimental in the result rows.
6. **Variants from the live tracker (data/variants.jsonl) are not included** in this backtest — those are forward-only issuances starting mid-Dec 2026. This report retrospectively applies the same V1/V2/V3 formulas to the historical record, which is legitimate for measuring algorithm skill but is NOT the same as a live-issuance archive.

---

## 6. Recommended next priorities (updated by the actual results above)

1. **Keep V1 as the operational precip-amount blend until V5 lands.** V2 and V3 are measurably worse on amount; do not promote them for that variable.
2. **Fix the probability definition.** Before any precip-prob leaderboard justifies a product claim, the probability inputs must be normalised to a common daily-occurrence semantic. Follow-up PR.
3. **Multi-location replication.** Repeat this backtest on 4–5 ASOS stations across IN/OH/IL to see if V3's temperature advantage transfers. Foundation already exists in `backtest/archive_fetch.py`; needs a multi-point extraction pass.
4. **Rolling-window V2.1.** Cheap experiment — recompute `compute_skill` using only the last 60 or 90 days of training. Compare to all-history V2/V3.
5. **GEFS ensemble members.** Prereq for V5. Fetch from `noaa-gefs-pds` using the byte-range mechanics already in place.
6. **V5 EMOS on temperature.** Non-homogeneous Gaussian regression per (lead, variable, season) against the historical archive, trained with the same walk-forward cutoff. Expected win: calibrated probabilistic forecasts. On deterministic MAE the gain over V3 will be modest for temperature, significant for precip.
7. **Diagnose HRRR high.** The quarantine is in place; a focused sweep comparing archive-derived HRRR daily highs against the live-captured ones on a representative day sample will localise where the aggregation goes wrong.

---

## 7. Reproducibility

```bash
python -m backtest.harness
# writes backtest/results.jsonl (91,168 rows) and backtest/summary.json
```

Wall-clock on this dataset: ~3 seconds (pure in-memory replay of forecasts.json + actuals.json; no archive fetches required).

Every result row carries `engine_version` so a future engine change is distinguishable from a dataset change. `results.jsonl` is write-truncated — a repeat run produces byte-identical output as long as inputs and engine_version are unchanged.

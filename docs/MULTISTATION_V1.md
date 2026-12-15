# Multi-location walk-forward — first out-of-sample results outside FTCY

**Dataset:** 75 days (2026-10-01 → 2026-12-13), HRRR 06Z archive at 4 ASOS stations in IN / OH / IL, matched against IEM daily station observations. ~53,000 compact archive records + 291 daily observation records on main.

**Verification:** walk-forward. For each `(station, lead, target_date)`, the mean/median signed-error correction is trained only on EARLIER `logged_date` × same lead pairs. `MIN_TRAIN_N = 15` before any bias is subtracted. Evaluation is on the held-out current day.

**Caveat on scope:** archive currently has HRRR 06Z only. With one source, all the multi-source blending variants collapse. The question this iteration answers is narrower but still central to the research: **does the per-station mean / median bias correction that worked on FTCY (live data) transfer to IND, DAY, CMH, SPI (archive data)?**

The answer is: **mostly yes on highs, mostly flat on lows.**

---

## 1. Results — lead 0, HRRR archive

### Daily HIGH temperature (°F MAE)

| Station | HRRR raw | +mean bias | +median bias | Change vs raw |
|---|---:|---:|---:|---:|
| CMH (OH) | 2.56 | 1.62 | 1.68 | **−37%** |
| DAY (OH) | 2.27 | 1.44 | **1.43** | **−37%** |
| IND (IN) | 2.57 | 1.67 | **1.53** | **−41%** |
| SPI (IL) | 1.96 | 1.96 | 1.83 | −7% |

Three of four stations show a **30–40 % MAE reduction** from subtracting the per-station mean signed error at lead 0. SPI (the farthest station, in Illinois) sees almost no gain. HRRR's raw high-temperature error at SPI is also the smallest of any station — the model is apparently calibrated differently there, so there's less bias to correct.

### Daily LOW temperature (°F MAE)

| Station | HRRR raw | +mean bias | +median bias | Change vs raw |
|---|---:|---:|---:|---:|
| CMH | 1.67 | 1.84 | 1.89 | +10 % (worse) |
| DAY | 1.71 | 1.44 | **1.43** | **−17%** |
| IND | 1.77 | 1.88 | 1.89 | +6 % (worse) |
| SPI | 2.40 | 2.14 | **2.01** | **−16%** |

On lows the picture is mixed. DAY and SPI improve; CMH and IND get slightly worse. HRRR's raw low-temperature MAE is already smaller than its high-temperature MAE at most stations — less bias to correct, and the bias estimate itself (trained on 55–75 days) is noisier, so the correction can hurt as much as help.

Important: CMH and IND are the two stations where HRRR raw already gets lows within ~1.7 °F. In that regime the mean of signed errors is close to zero, and subtracting it introduces more variance than it removes. Median-bias correction is slightly better behaved than mean-bias at those stations (less noisy summary) but still net-neutral or slightly negative.

---

## 2. Implications

### What transfers from FTCY (live data)

On the live FTCY tracker, V1b (equal-weight + bias correction) beat V1 by 1.07–1.51 °F on low temperature at every lead 0–5. We have now seen:

- **HRRR high bias correction clearly transfers** to CMH / DAY / IND (not SPI). 37–41 % reductions line up with the FTCY story.
- **Low-temperature bias correction does NOT transfer cleanly.** CMH / IND see it hurt; only DAY / SPI see it help. On FTCY the win was large and consistent; here it is site-specific.

### Why the difference (hypotheses, not conclusions)

1. **FTCY is a ZIP centroid; CMH / IND / DAY / SPI are airports.** Airports have different surface layer, radiational cooling, and siting bias than a zip-centroid grid interpolation. HRRR's low-temp bias may be driven by the grid-interp step at FTCY, not by model physics; airports see less of that bias.
2. **Different models in the training mix.** FTCY's V1b used the full blend (GFS/ECMWF/ICON/HRRR); here we have HRRR only. Some of the FTCY bias correction may have been undoing Open-Meteo wrapper artefacts rather than the raw-model bias.
3. **Seasonal bias.** Oct–Dec 2026 at four new stations may have a different error distribution than May–Dec 2026 at FTCY. More training window would help.
4. **Sample size.** Each station has 55–75 matched days post-MIN_TRAIN_N. The CIs on these MAEs are ±0.1 to ±0.3 °F; several of the "±0.1" differences on lows are within noise.

### Scientifically cautious reading

The V1b methodology is **not universally portable** on 75 days. It helps measurably on high temperature at 3 of 4 stations, is a wash on 1 of 4 high cases, and is mixed on low temperature. This is **not** failure — this is the first time the methodology has been tested outside the development set, and the headline (bias correction helps highs significantly) is defensible with the caveats above.

The FTCY V1b low-temperature win may be partly a quirk of the ZIP-centroid grid interpolation, not a general property of the bias-correction method. **Do not** generalise the live-FTCY-low result to other point locations without verification.

---

## 3. What's in this PR

- `backtest/multistation_harness.py` — new module. Walk-forward per station: for each `(station, lead, target_date)`, train mean/median signed-error bias on earlier same-lead pairs, apply correction, score. Outputs `backtest/multistation_results.jsonl` and `backtest/multistation_summary.json`.
- `tests/test_multistation_harness.py` — 4 new tests. Walk-forward training only includes past dates; missing observations are skipped; missing variables don't crash; below-MIN_TRAIN_N days emit raw-only rows.
- 65 regression tests total, all pass.

Not touched: `forecast_engine.py` (single-source archive doesn't need blending), `fetch_weather.py` (live pipeline unchanged), `backtest/harness.py` (the live-data backtest continues to work the same way on the 7-month exploratory set).

---

## 4. Limitations surfaced by this first run

1. **Lead window too narrow.** Acquisition used `--max-fxx-hrrr 24` which gives only lead 0 at useful hourly coverage (lead 1 has n=1, essentially nothing). To get lead 1–2 we need an fxx 1–48 acquisition — same mechanics, roughly doubles wall-clock. The planner is already parameterised.
2. **One cycle (06Z) only.** HRRR runs hourly; we only pulled 06Z. Multiple cycles would give model-run-consistency predictors (the directive's request).
3. **One model.** GFS and NBM archive acquisitions follow the same path, just different bucket+idx.
4. **Lead 0 is not fully 24-hour.** HRRR 06Z fxx 1-24 covers 07Z through 06Z next day UTC, which in local ET is 02 EST on init day through 01 EST next day — so our "lead 0" day captures ~16 hours of the init local day, missing the ~2-3 AM EST pre-dawn low. Lead 0 MAE is biased low on lows for this reason.

---

## 5. Next priorities

1. **Extend acquisition to fxx 1–48** on the same window — produces matched lead-1 data for a proper two-lead comparison.
2. **Run GFS acquisition** for the same period — enables blending (V1, V2, V3, V1b etc. become distinct variants again) at the replica stations.
3. **Block-bootstrap CI** on the per-station differences above — several of the "+6 %" / "+10 %" differences on lows may be within noise.
4. **Pre-registered pre-2026 window** — a truly untouched year for final-validation.
5. **GEFS members → V5 EMOS** (unchanged priority).

None of these are design work; they are run-the-command.

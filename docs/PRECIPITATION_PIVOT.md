# Precipitation research pivot — framework + dispatched acquisition

**Status:** research priority officially shifted from temperature to precipitation. Temperature algorithms continue to run and be scored by the existing harness but are no longer the subject of new development. This doc records the pivot, the metrics framework in place for precipitation, the acquisition dispatched in the background, and the honest state: **no new precipitation results yet** — the APCP data arrived yesterday's workflow was not APCP-focused; the first precipitation-specific acquisition is dispatching now.

---

## 1. What changed in scope

**Previous primary question (May–Dec 2026):** can bias-corrected multi-model blending beat raw NWP temperature forecasts? Settled: yes on highs, mixed on lows, with the methodology generalising partially across stations.

**New primary question:** can we improve precipitation onset timing, ending timing, event totals, hourly intensity, daily accumulation, probability of measurable precipitation, probability of exceedance at meaningful thresholds, dry-window duration, and heavy-precipitation risk — against raw NWP and against established forecasters (BAM / NWS / NBM)?

Secondary: snowfall accumulation and transition timing.

**Explicit directive:** *"Do not assume that methodologies successful for temperature will be successful for precipitation."* The V1b bias-correction story that won on temperature almost certainly does not transplant onto precipitation, as we already saw: V3's mean-signed-error bias correction was the WORST variant for daily precip amount (mean of signed error overcorrects a skewed, bounded distribution). The right mathematics is distribution-aware post-processing (EMOS with censored shifted gamma, or two-stage occurrence × conditional accumulation).

---

## 2. Scoring framework (this PR)

New module `backtest/precip_metrics.py` with the scoring primitives the precipitation harness needs:

| Category | Functions |
|---|---|
| Deterministic accumulation | `mae`, `rmse`, `bias` |
| Event detection at threshold θ | `contingency_table` → `pod`, `far`, `csi`, `bias_score` |
| Probabilistic | `brier`, `reliability_diagram` (n-bin reliability curve) |
| Hourly timing | `onset_hour`, `onset_hour_error`, `dry_window_longest` |
| HRRR-specific | `diff_cumulative` (hourly increments from cumulative APCP) |

Canonical thresholds built in (modifiable at call site):
- **0.01"** — "measurable precipitation" (NWS convention)
- **0.10"** — moderate
- **0.50"** — heavy

The threshold comparison is strict (`> θ`, not `≥`), so a raw 0.01" day is correctly classified as dry — matching how NWS rounds reports.

20 regression tests cover: four-outcome contingency classification, strict-threshold boundary, POD/FAR/CSI formulas, NaN on no-events, Brier identity on perfect forecasts, Brier numerical identity, reliability-diagram shape, onset-hour signed error (positive = late), dry-window run-length, cumulative-APCP differencing including gap handling (returns None rather than attributing rain to the wrong hour) and interpolation-boundary noise handling (max(0, …) clips tiny negatives).

**84 regression tests total, all pass.**

---

## 3. Verification horizons specified

Per directive, performance will be reported separately by forecast-horizon band once we have the data:

| Band | Example use case |
|---|---|
| 0–6 h | Nowcasting (requires radar; follow-up) |
| 6–24 h | Next-day planning — spray windows, outdoor events |
| 24–48 h | Day-after-tomorrow — hay cutting, field work |
| 3–5 days | Weekly agricultural planning |
| 6–10 days | Long-range outlook — operations scheduling |

The harness `precip_harness.py` (to be written next PR once acquisition data lands) will emit scored rows tagged by horizon band so reports can be stratified directly.

---

## 4. Data acquisition — dispatched, in progress

Status of the dispatched workflow (started with the pivot):

```
{"start": "2026-10-01", "end": "2026-12-13", "what": "forecasts",
 "models": "hrrr", "cycles": "6", "vars": "APCP_srf",
 "max_fxx_hrrr": "24"}
```

~75 days × 1 cycle × 24 fxx × 1 variable × 5 stations = 1,800 work units ≈ 2 min at 14 units/s, plus idx file roundtrips. Expected total wall-clock ~5 min. Will commit to main on its own (fix for the push race is already in).

When that lands, `backtest/data/hrrr/2026-10.jsonl` through `2026-12.jsonl` will have APCP_srf records at every fxx — the HRRR-specific cumulative differencing is in `precip_metrics.diff_cumulative`. IEM `pday` observations for 4 stations (CMH/DAY/IND/SPI) are already on main for the same window.

### What's still missing before full-fidelity precipitation backtest

1. **GFS APCP** — different accumulation convention (step-range), requires a separate code path in loader. Low effort once APCP infrastructure is in place.
2. **GEFS ensemble members** — prereq for EMOS and for the probability leaderboard. Different S3 bucket (`noaa-gefs-pds`), same byte-range mechanics.
3. **MRMS QPE** at the replica stations — the live tracker already uses IEM's `iemre/daily` endpoint for MRMS at FTCY; parameterising across the 4 replicas is one line of fetcher code.
4. **Radar for 0–6 h nowcasting** — out of scope for this iteration; separate NEXRAD / MRMS grid handling.
5. **Hourly ASOS precipitation** (not just daily `pday`) for sub-daily verification. IEM exposes it via a different endpoint.

---

## 5. Algorithm candidates planned (not yet implemented)

Per directive, in priority order:

1. **Daily accumulation** — matched-sample bootstrap of raw HRRR APCP vs raw GFS APCP vs NBM at each station. First measurement of which model wins the baseline.
2. **Multi-model blend (simple mean + skill-weighted)** — same V1/V2 math from temperature but on precip amount; expected to help modestly, bounded by the 7-month FTCY finding that any bias correction regresses.
3. **Two-stage occurrence × conditional accumulation** — logistic regression on wet-day probability + gamma regression on wet-day amount. This is where precipitation forecasting departs from temperature.
4. **Censored Shifted Gamma EMOS** — standard reference, needs ensemble (GEFS).
5. **Onset-timing bias correction** — per-model offset in hours, trained on hourly series, applied to the forecast valid-hour timestamps.
6. **Snowfall** — snow-to-liquid ratio modelling, atmospheric temperature profile, probabilistic accumulation. Deferred until we're clearly getting rain right.

---

## 6. What we have NOT done this PR

**Explicitly not:**

- Any precipitation accuracy result on real data — the acquisition is still running. Any number produced in this PR would be fabricated.
- Any claim about which method is best — the framework is in place but has run only on synthetic test data.
- Any production change — live pipeline still writes `data/custom_forecast.json` based on the temperature variants.

**Explicitly yes:**

- Metrics module with 20 tests, synthetic-input only.
- APCP acquisition dispatched (visible in GitHub Actions UI).
- Documented pivot so the research record shows the directive change explicitly.

---

## 7. Next steps (strictly ordered)

1. ⏳ Wait for the APCP acquisition to land on main (~5 min from dispatch)
2. Write `backtest/precip_harness.py` — loads APCP via `archive_loader`, applies `diff_cumulative` to reconstruct hourly rates, sums per local-ET day, joins against IEM `pday` observations, scores with `precip_metrics`
3. **Report first numbers** — HRRR daily-accumulation MAE at each station and Brier at 0.01" / 0.10" / 0.50"
4. Dispatch GFS APCP + MRMS QPE acquisition
5. Blend experiments (V1/V2-equivalents on precip)
6. Dispatch GEFS member fetch
7. CSG EMOS

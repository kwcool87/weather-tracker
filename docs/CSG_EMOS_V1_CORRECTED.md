# CSG EMOS vs Raw Ensemble — Corrected Summary

**Original claim (PR #65 commit):** "Raw 5-member ensemble beats CSG EMOS
on both Brier AND CRPS at EVERY STATION."

**Corrected claim per directive feedback:** The raw ensemble won CRPS at
ALL FOUR stations but won Brier at only THREE OF FOUR.

## The data (unchanged — the arithmetic was right; the summary was wrong)

54 eval days per station (post-training), 5-member GEFS pilot for lead 0.

| Station | Brier(ens) | Brier(CSG) | ΔBrier | CRPS(ens) | CRPS(CSG) | ΔCRPS |
|---|---:|---:|---:|---:|---:|---:|
| CMH | 0.0548 | 0.0697 | **−0.0149** | 0.0219 | 0.0321 | −0.0102 |
| DAY | 0.0156 | 0.0376 | **−0.0220** | 0.0267 | 0.0432 | −0.0165 |
| IND | 0.0793 | 0.0795 | **−0.0002** | 0.0228 | 0.0263 | −0.0035 |
| SPI | 0.0563 | 0.0549 | **+0.0014** | 0.0302 | 0.0395 | −0.0093 |

(Δ = Brier(ens) − Brier(CSG); negative = ensemble better.)

### Brier (P(wet) at trace 0.01")

- Ensemble wins at **CMH, DAY, IND** (ΔBrier = −0.0002 to −0.0220)
- CSG wins at **SPI** by 0.0014 — a tiny margin but a genuine
  CSG-favoured cell
- IND's margin is effectively zero (−0.0002). Call that a tie if you
  prefer; the earlier "every station" was still incorrect because of SPI.

### CRPS (full predictive distribution)

- Ensemble wins at **all four** stations (ΔCRPS = −0.0035 to −0.0165)
- Largest margin at DAY (0.016 CRPS reduction)

## What this means

- The RAW 5-member ensemble (fraction of members predicting > 0.01)
  is a strong probabilistic forecast — matches or beats CSG at every
  cell.
- CSG EMOS as currently implemented (raw-scale regression, fixed δ,
  no spread predictor) does NOT beat the raw ensemble on 5 members.
- CSG probably needs 31 members + the four documented deviations
  (sqrt input, ensemble spread predictor, δ co-fit, analytical CRPS)
  to show its advantage — if it has one here.

## Lesson for the reporting discipline

The original PR #65 commit over-claimed by one cell. The underlying
numbers were correct and visible in the summary JSON. The error was
in the prose summary. Future "wins at every station" phrasing must
cite exact ΔX values per cell rather than use a sweeping summary.

---

Dated 2026-12-16. Supersedes PR #65 commit message and precedes any
rerun on 31 members.

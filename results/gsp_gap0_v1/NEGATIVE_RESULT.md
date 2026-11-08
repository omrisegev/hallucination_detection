# Negative result: GAP that can flag nothing (Step 522)

**Hypothesis (one sentence):** GAP's forced flag per answer and channel causes both GSP's missing "no error" decision
and its prevalence errors; votes that can flag nothing fix both without losing elsewhere.

**Date / step:** 2026-11-08, Step 522

**Population.** 16 cells (PRMBench, Socratic, Hard2Verify, ProcessBench × 4 PRMs). The same fit and evaluation
populations as `c4u_external_v1` and `c4u_processbench_v1`.

**Exposure.** All 16 cells were inspected before, so this is development evidence.

**Pre-declared.** `PROTOCOL.md`, written before the run. Numbers are from `RESULTS.json`. Cells are written Qwen-7B /
Qwen-72B / PURE / RLHFlow.

## Arms compared

| arm | what it is | ProcessBench F1 (own count) | PRMBench PRMScore vs frozen |
|---|---|---|---|
| reference: C4.U (frozen) | GAP votes | 1.3 / 0.9 / 0.5 / 0.0 | 0 |
| reference: PRM alone | reward < .5 | 72.9 / 78.2 / 52.6 / 29.2 | n/a |
| reference: GSP + PRM gate and count | Step 521's best | 69.7 / 75.6 / 42.6 / 29.8 | n/a |
| GAP0-median | GAP and above the cell median | 49.9 / 45.1 / 8.1 / 0.0 | +0.2 / 0.0 / +0.1 / −0.1 |
| GAP0-fixed | GAP and above the fixed-point quantile | 63.5 / 65.9 / 44.2 / 0.0 | −2.7 / −1.4 / −2.2 / −2.2 |
| ABS-fixed | absolute level above the fixed-point quantile | 66.1 / 74.0 / 33.6 / 6.2 | −3.4 / −3.5 / −1.1 / −5.3 |

**Win/loss record on ProcessBench against the PRM alone.** Every variant scores below the PRM in all 4 PRMs, and every
paired CI excludes 0 (`TABLES.md` section 3).

**Against frozen C4.U on the other 3 benchmarks.**
- GAP0-median is level, within 2 points in all 12 cells.
- The two fixed-point variants lose in most cells. The exception is ABS-fixed on Hard2Verify RLHFlow, which gains
  +25.8.

## Three plausible reasons it failed

1. **The forced flag explains "no error", not the size of the count.**
   - ProcessBench answers with count 0 reach 31-38% on the Qwen PRMs, against 34.7% true.
   - On Hard2Verify the estimated prevalence stays .16-.21 against a true .40, and on Socratic it stays .18-.30
     against .34.

   So the under-count has another cause.
2. **The absolute floor trades PRMBench and Socratic for ProcessBench.**
   - A floor high enough to give zero counts (the fixed-point quantile) also removes true flags on benchmarks where
     almost every answer has an error.
   - The median floor keeps PRMBench, but it is too low to give zeros.
3. **The fixed point is not stable.**
   - 19 of 32 runs stop at the cap, mostly in small two-value oscillations.
   - Hard2Verify Qwen-7B (GAP0-fixed) swings between .054 and .095.

   A self-consistent prevalence needs a fixed point that is identified, which this iteration does not guarantee.

## Verdict

- [ ] closes the DIRECTION
- [x] closes these three IMPLEMENTATIONS only. Absolute votes that can say "no error" do work on ProcessBench, and
  that mechanism stays open. What fails is a single absolute floor shared by every benchmark. The separate under-count
  on Hard2Verify and Socratic is not explained by GAP's forced flag.

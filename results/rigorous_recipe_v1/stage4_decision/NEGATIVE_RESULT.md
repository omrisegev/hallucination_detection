# Negative result: a label-free global plug-in threshold (stage 4) instead of per-answer top-k(round ΣP) on C10 and C13

**Hypothesis (one sentence):** PRMScore is a pooled F1, so its Bayes-optimal rule for calibrated probabilities is one global threshold (Lipton et al. 2014). Choosing that threshold label-free from the carry's posterior (plug-in expected PRMScore) should beat the per-answer rounded count.

**Date / step:** 2026-11-06, Step 511 (approved plan, stage 4). Omri's design choices: hybrid primary, direct alongside, max(1) and a labelled oracle threshold as references only, carries C10 and C13 only.

**Benchmark / population:** the evaluation rows of C10 / C13.
- PRMBench R1, 4 PRMs, true step error rate .158.
- Socratic R0, 4 PRMs, true step error rate .343.
- Paired bootstrap, 2000 draws, source-grouped on Socratic, with the threshold held fixed.

## Arms compared

PRMScore minus (a), ordered Qwen-7B / Qwen-72B / PURE / RLHFlow (`RESULTS.json`). Bold means the 95% CI excludes 0.

| arm | what it is | PRMBench R1 | Socratic R0 | vs reference |
|---|---|---|---|---|
| reference: C10 (a) | top-k(round ΣP), min k = 0 | 71.47, 73.06, 69.93, 67.20 | 72.69, 60.14, 67.38, 55.87 | — |
| simple control: AUTO+GAP | advisors' reference | 69.87, 70.18, 69.06, 65.92 | 65.48, 60.41, 63.45, 57.66 | below C10 in 6/8 |
| C10 b1h (primary) | count = #{P > t}, top-k by r, t by plug-in | **−0.38, −0.47**, −0.14, **−0.60** | **−0.67, −0.47**, +0.04, +0.40 | 0 wins / 5 losses / 3 n.s. |
| C10 b1d | flags = {P > t} | **−1.84, −1.69, −1.77, −1.28** | **−1.91, −1.34**, −0.25, **−1.20** | 0 / 7 / 1 |
| C10 b2 | isotonic P on r, threshold on r | **−1.42, −1.15, −1.45, −3.13** | **+0.94, +0.68**, +0.14, **+1.40** | 3 / 4 / 1 |
| C13 b1h | as C10 b1h, on C13 | +0.02, **+0.42, +0.26, +0.65** | **−0.38**, −0.22, **−0.72, −3.42** | 3 / 3 / 2; C13 − C10 under b1h: 0 wins |
| labelled ceiling: oracle b1h on C10 | best hybrid threshold chosen with labels | **+0.23**, −0.14, −0.12, +0.10 | −0.23, **+1.69, +0.65, +0.57** | little headroom on PRMBench |

> **Correction (Step 512, `review_after_stage4/SUMMARY_HE.md`):** miscalibration explains only the hybrid rule's small loss (up to 0.6).
> - **The direct and isotonic rules lose on all 4 PRMBench cells even with a labelled oracle threshold** (direct −0.57/−1.41/−1.09/−1.28; isotonic −1.10/−1.04/−1.42/−2.84). So the binding constraint is the rule family itself: a global threshold on answer-normalized scores.
> - **The "+0.23 ceiling" holds for C10 only.** C13's oracle hybrid reaches +0.94 over its own (a).

## Three plausible reasons it failed

1. **The posterior is not calibrated.**
   - **The plug-in is far too optimistic:** it predicts a PRMScore of 70–89, and the realized score is 39–74.
   - **Labelled reliability:** steps with P ≈ .95 are errors in only 55–75% of cases on PRMBench, so the chosen threshold is wrong.
   - **The isotonic projection lowers the ECE** (C10 .08–.11 → .03–.06 on PRMBench), but it changes the location rule as well (see 3).
2. **On PRMBench the per-answer rounded count is already near the best global threshold.**
   - **Even a labelled oracle** threshold of the same family gains at most +0.23.
   - **The binary posterior is coarse:** it has 32–64 distinct values (2^K).
   - **Ranking by it costs within-AUC:** .843 → .814 on C10 Qwen-7B. That is why the direct rule loses everywhere.
3. **A global threshold on the ranking score (b2) redistributes flags across answers by score level.**
   - **On Socratic** this helps C10 in 3 of 4 cells, and the labelled ceiling there reaches +2.74.
   - **On PRMBench** it hurts in every cell, likely because answer-z channels make r non-comparable across answers (mechanism not tested).

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (plug-in on the uncalibrated binary posterior, single global threshold, b1h/b1d/b2); the idea stays open

## What would reopen it

- **A label-free calibration of the posterior** before the plug-in. None exists yet (Step 488).
- **A ranking score made comparable across answers,** or a threshold per answer-length stratum, for b2 on PRMBench.
- **A Socratic-only reading of b2's gain,** which would need a label-free switch.

**Source files:** `run.py`, `plot.py`, `RESULTS.json`, `run.log`, `SUMMARY_HE.md`, `01_rules_vs_a.png`, `02_plugin_pred_vs_real.png`, `03_reliability.png`.

These come from `python run.py` (8 cells × 2 carries, 111 s). C10 and C13 parity is asserted 8/8 against both RESULTS.json files, and the vectorized top-k is asserted equal to `E.topk_flags`.

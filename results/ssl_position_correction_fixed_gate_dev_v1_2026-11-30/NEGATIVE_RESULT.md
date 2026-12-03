# Negative result — Position correction with the SynCal gate held fixed

**Hypothesis (one sentence):** Removing the opening-position bias in the within-answer head improves first-error localization at SynCal's original flag budget.

**Date / step:** 2026-11-30, Step 532.

**Benchmark / population:** The complete SynCal dev splits. ProcessBench has 1,695 answers in 1,423 question groups, including 1,095 answers with a first-error label. PRMBench has 3,499 answers in 354 groups, with 42,139 steps in the official evaluation mask. The original dev label and split contracts are unchanged. Source `RESULT.json`.

## Arms compared

| Arm | ProcessBench exact first errors | ProcessBench F1 | PRMBench PRMScore |
| --- | ---: | ---: | ---: |
| SynCal | 350 | 43.64 | 68.91 |
| Step position correction | 347 | 43.44 | 68.92 |
| Step and token position correction | 346 | 43.39 | 68.91 |

**Win/loss record:** On ProcessBench, step correction rescued 0 and lost 3 exact hits relative to SynCal. Its paired F1 change was −0.19 points [−0.46, 0.00]. The combined correction rescued 0 and lost 4, for −0.24 points [−0.51, −0.04]. The token correction added to step centering rescued 1 hit and lost 2. On the official PRMBench first-error diagnostic, step correction rescued 1 and lost 0, while the combined correction rescued 1 and lost 1. Intervals use 2,000 paired question-group bootstrap draws, conditional on the fitted arms. Source `RESULT.json`.

## Three plausible reasons it failed

1. The frozen global cutoff and flag budget limit where ranking changes can affect the result. Of 1,143 open ProcessBench answers, 563 had a spare eligible step. The first predicted step changed on only 9 answers with step centering and 10 with both corrections. Sources `processbench_FROZEN_FLAGS.npz` and `RESULT.json`.
2. The opening-position suppression sometimes displaced real early errors. Every exact ProcessBench hit lost to either corrected arm started at step 0 or 1, and the replacement was late. Source `RESULT.json`.
3. Even before global filtering, ordinary GAP included the ProcessBench onset on 640 baseline answers, 632 with step centering and 631 with the combined correction. The representation change altered the candidate ranking without recovering onset coverage on this dev pool. Source `RESULT.json`.

## Verdict

- [ ] Close the direction.
- [x] Close this implementation only. Under the frozen global cutoff and flag counts, neither correction improved ProcessBench dev localization.

## What would reopen it

An end-to-end experiment with a newly calibrated global head and a matched threshold-only control would test whether position correction adds value when the set of threshold-eligible steps can change.

**Source files:** `PROTOCOL.md`, `run.py`, `TABLES.json`, `FREEZE.json`, `RESULT.json`, and the two local `*_FROZEN_FLAGS.npz` files. Exact commands, source hashes, and full dev coverage are recorded in `FREEZE.json` and `RESULT.json`.

# Negative result: PRM votes as pseudo-labels for the per-answer count (Step 528)

**Hypothesis (one sentence):** the PRM's error rates (sensitivity psi, specificity eta) can be estimated from the cell
without labels, and correcting its votes with them gives each answer the right number of flags, better than frozen
C4.U's count.

**Date / step:** 2026-11-09, Step 528, recipe id `C4U-rank+PRMnoise-count-v1`.

**Population.** 12 cells: PRMBench, ProcessBench and Hard2Verify, each with 4 PRMs. Fitting uses every step of a cell.
Scoring uses the official evaluators.

**Exposure.** Every cell had been inspected before, so this is development evidence.

**Pre-declared.** `PROTOCOL.md`, approved plan, amended only before scores were read (§8). Three independent reviews:
`REVIEW_1-3.md`. Numbers come from `RESULTS_stage0/1/2.json`. Cells are written Qwen-7B / Qwen-72B / PURE / RLHFlow.

## Arms compared (PRMBench official PRMScore)

| arm | what it is | PRMScore | vs frozen C4.U (refit 95% CI) |
|---|---|---|---|
| reference: C4.U (frozen) | its own count | 71.44 / 72.58 / 69.94 / 67.88 | 0 |
| reference: PRM alone | reward < .5 | 65.49 / 68.18 / 65.31 / 54.43 | n/a |
| **NC-HW** (primary) | count = sum of the noise-corrected q; C4.U order | 69.89 / 71.40 / 68.47 / 60.46 | −1.55 [−1.95, −1.17] / −1.17 [−1.54, −0.85] / −1.47 [−1.92, −1.06] / −7.42 [−8.05, −6.72] |
| A-EB | answer-level corrected count | 69.20 / 70.87 / 65.82 / 60.46 | −2.24 / −1.70 / −4.12 / −7.42 (all CIs below 0) |
| PRM-raw (control) | uncorrected PRM count; C4.U order | 66.09 / 69.15 / 66.41 / 60.46 | n/a |
| CONST (control) | the same k for every answer | 71.25 / 72.71 / 69.26 / 65.35 | n/a |

**Win/loss record.**
- **Stage B:** no cell passed the label-free diagnostics, so none was eligible for adoption.
- **Appendix scores:**
  - NC-HW is below C4.U in 4 of 4 PRMBench cells (all refit CIs below 0).
  - NC-HW is above the PRM alone in 4 of 4 PRMBench cells.
  - NC-HW is below the PRM alone in 3 of 3 estimable ProcessBench cells (−5.8 / −6.2 / −8.1 F1).

## Three plausible reasons it failed

1. **The PRM and the telemetry make the same mistakes.**
   - The estimate needs them to err independently given the true label. They do not: within the true label, the PRM's
     vote rate rises with the telemetry score in every cell. On PRMBench Qwen-7B erroneous steps it goes from .09 to
     .56 across telemetry quintiles; on ProcessBench Qwen-72B, from .56 to .99.
   - The Hui-Walter fit therefore over-estimates how many errors the PRM catches: psi +.14 / +.13 / +.21 on PRMBench,
     against a true psi of only .31-.39 (Qwen-7B .305).
   - The label-free diagnostics caught this in every cell (S2, S5, S1). The sign test declared in advance did not.
2. **PRMBench rewards a tight count near its built-in k = 2, not an answer-specific one.**
   - NC-HW's count follows the true count better than C4.U's: correlation .25 vs .14 on Qwen-7B answers with a
     scored step.
   - But it leaves 10.8% of those answers unflagged, against a true 2.8%.
   - The same k = 2 for every answer ties C4.U at both Qwen PRMs.
3. **On ProcessBench the correction does not improve on the PRM's own decision.**
   - NC-HW says "no error" almost only where the PRM already does, and it is less accurate on correct answers
     (82.5 / 81.4 / 81.0% vs 89.0 / 86.7 / 84.5%).
   - Its location (C4.U's order) is also weaker than the PRM's first crossing: −3.3 / −2.6 / −10.0 F1 with the PRM's
     own gate.

## What holds

- **Correcting the PRM's under-flagging is real.** NC-HW beats the uncorrected PRM count by +3.8 / +2.3 / +2.1 PRMScore
  (0 at RLHFlow, where the fit sits on the boundary).
- **The estimator needs only part of the cell.** 25% of the question groups gives the same score. But PRMScore barely
  moves with psi (±.10 moves it less than 0.5), so this is a weak test.

## Verdict

- [x] closes the DIRECTION as built here: estimating the PRM's error rates from its agreement with this telemetry. The
  assumption it rests on is measured to be false in every cell.
- [ ] Not closed: a second, PRM-free test that errs independently of the PRM (e.g. a different model's judgement)
  could restore identifiability. That would need new data and a new recipe id.

# Negative result — five-agent search to raise ProcessBench F1 of Rule C

**Hypothesis (one sentence):** inside the current label-free method (two heads, L-SML, GAP, synthetic
pseudo-benchmark), a change to the location, the threshold structure, the head combination, the pseudo-benchmark or
the head-2 score raises ProcessBench F1 over Rule C without lowering PRMBench PRMScore.
**Date / step:** 2026-11-22, Step 530
**Benchmark / population:** dev side of the 2026-11-19 split (`results/ssl_step_threshold_v1/`):
- ProcessBench, 1,695 answers / 1,423 question groups (official F1, mean over 4 subsets);
- PRMBench, 3,499 answers / 354 groups (official PRMScore);
- telemetry from a standalone Qwen2.5-Math-7B-Instruct, no PRM;
- test-side labels removed from the workspace;
- 2,000-draw question-group bootstrap.

## Arms compared
The primary endpoints are PB F1 and PRMBench PRMScore. The skill's within-AUC column is replaced by PRMScore, the
official PRMBench metric used for this decision.

| arm | what it is | PRMB PRMScore (dev) | PB F1 (dev) | vs reference |
|---|---|---|---|---|
| reference (incumbent) | Rule C: GAP flags kept where sg > tau, tau from the matched-prefix pseudo-benchmark | 68.91 | 43.64 | — |
| simple control | no gate: GAP flags everywhere (`BRIEF.md`) | 68.33 | 0 | PB -43.64 |
| simple control | label-free pi-hat answer gate by sC (`BRIEF.md`) | 65.81 | 40.98 | PB -2.66, PRMB -3.10 |
| candidate (P1 best) | location back-off to the head-2 change point | 69.17 | 44.40 | PB +0.76 [-0.30, +1.92], PRMB +0.26 [+0.09, +0.42] |
| candidate (P2 best) | selective per-stratum tau | 69.40 | 43.53 | PB -0.11 [-0.81, +0.57], PRMB +0.49 [+0.06, +0.91] |
| candidate (P3 best) | open if mean sg over GAP flags > t | 68.65 | 43.16 | PB -0.47 [-1.85, +0.84], PRMB -0.27 [-0.52, -0.01] |
| candidate (P4 best on PB) | length-reweighted pseudo-pairs | 67.68 | 44.09 | PB +0.46 [-1.02, +1.84], PRMB -1.23 [-1.56, -0.90] |
| candidate (P5 best) | regrouped head 2, Parisi + SML weights | 68.89 | 43.08 | PB -0.55 [-2.49, +1.38], PRMB -0.02 [-0.25, +0.22] |

Candidate numbers come from `verify/VERIFY_AGENTS.json` (independent re-scoring of the frozen flags). All 15 variants
are in `README.md` section 2.

**Win/loss record:** 15 candidates vs Rule C.
- PB point estimates: 5 above Rule C, 10 below. None has a 95% CI above 0; one is significantly below (P2 V3,
  -2.32 [-4.08, -0.57]).
- PRMBench: 3 significant gains, 4 significant losses.
- Best candidate on the primary endpoint (PB F1): +0.76 [-0.30, +1.92]. The CI includes 0: **yes**.

## Three plausible reasons it failed
1. **The threshold has little headroom.** One global tau is already near its label-chosen optimum: PB 44.28 at the
   best single tau vs 43.64 (`agents/agentP4/out/RESULT.json`). Per-subset label-tuned taus reach about 44.7
   (`agents/agentP2/out/RESULT.json`). No label-free threshold structure can do better than these label-chosen
   ceilings.
2. **The calibration source cannot see the errors that matter.** In the matched-prefix pseudo-benchmark:
   - the error is always the last step;
   - the error is never at step 0, while 11.8% of erroneous PB dev answers fail there
     (`agents/agentP5/out/RESULT.json`);
   - the answer-level score is invisible;
   - the bias points opposite ways on PB and PRMBench.

   So it rewarded later reports (P3) and step-0 suppression (P5), and it mis-ranked the location variants (P1).
3. **Head-2 separation limits the "no error" decision.** Every alternative head-2 construction separated worse than
   Rule C's even at its best label-chosen threshold: 43.27 / 43.31 / 41.57 vs 44.09
   (`agents/agentP5/out/RESULT.json`).

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (roster, lambda, readout, bank); the idea stays open

These 15 designs, calibrated on the prefix pseudo-benchmark, did not reach the pre-declared bar. Two of them (location
back-off, per-stratum tau) moved in the right direction on at least one benchmark, and the calibration source itself
was found to be the limiting piece.

## What would reopen it
A full-answer synthetic benchmark with errors at any step, step 0 included (`results/synthetic_benchmark_v2/PLAN.md`).
On it, the location back-off and the per-stratum taus would be re-derived label-free, then evaluated once on dev
against Rule C with the same pre-declared criterion.

**Source files:**
- `verify/VERIFY_AGENTS.json`, from `python verify/verify_agents.py <workspace> <out.json>`;
- `agents/agentP<k>/FROZEN.md`, `agents/agentP<k>/out/RESULT.json` and `EVAL.json`;
- `BRIEF.md`.

n_checked / n_total:
- 15 / 15 variants re-scored;
- 1,695 / 1,695 PB dev answers;
- 3,499 / 3,499 PRMBench dev answers.

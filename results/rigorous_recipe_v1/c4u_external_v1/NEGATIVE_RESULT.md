# Negative result — frozen C4.U on Hard2Verify (external development check, R1)

**Hypothesis (one sentence):** The frozen recipe `C4U-parisi-within-jaffe-cross-v1`, fitted on each Hard2Verify cell
without labels, scores above the historical label-free incumbents AUTO+GAP and TELE16+GAP on Hard2Verify's official
step metric.
**Date / step:** 2026-11-08, Step 518
**Benchmark / population:** Hard2Verify, gold file `hard2verify_gold.json` (200 answers)
- **Fit:** every answer the PRM scored (181 / 181 / 182 / 200).
- **Evaluation:** the fixed 177-answer common set, 79 problems.
- **Bootstrap:** problem-grouped; 1,000 draws, each refitting the whole pipeline.
- **Exposure:** Hard2Verify was already exposed (Research_Directions.md), so this is development evidence, not
  untouched confirmation.

Pre-declared in `PROTOCOL.md` (revision 2, approved 2026-11-08, amendment 1). Numbers below are from `RESULTS.json`
unless another file is named. Cells are written Qwen-7B / Qwen-72B / PURE / RLHFlow. "Official" is the harmonic mean
of TPR and TNR × 100.

## Arms compared
| arm | what it is | H2V official | H2V within-AUC | vs reference (official, refit 95% CI) |
|---|---|---|---|---|
| reference (incumbent) AUTO+GAP | L-SML on [z(PRM), 16 stored telemetry channels], GAP flag count | 45.59 / 46.03 / 38.70 / 35.49 | .570 / .563 / .471 / .486 | — |
| simple control TELE16+GAP | L-SML on the 16 telemetry channels only, GAP count | 46.71 / 45.37 / 38.19 / 35.36 | .561 / .562 / .480 / .500 | (reference for the second contrast) |
| PRM+GAP (mandatory) | the PRM alone, GAP count, better of two scales (chosen with labels) | 45.82 / 35.52 / 50.76 / 5.11 | .638 / .513 / .763 / .185 | — |
| candidate C4.U | frozen recipe on R1 (18 columns), posterior count | 37.79 / 34.61 / 35.96 / 21.96 | .610 / .559 / .502 / .478 | −7.80 [−17.95, +4.54] / −11.42 [−15.39, +3.00] / −2.74 [−10.06, +8.22] / **−13.54 [−31.71, −3.94]** |

C4.U − TELE16+GAP (official, refit CI): −8.91 [−19.20, +4.12] / −10.76 [−14.64, +4.57] / −2.23 [−9.95, +6.84] /
**−13.40 [−32.26, −4.22]**.

**Win/loss record:** C4.U against AUTO+GAP is 0–4 on the point estimate. On the refit CI it is 0 above 0, 3
including 0, and 1 below 0 (RLHFlow). Against TELE16+GAP the record is the same: 0–4, and 0 / 3 / 1. Paired CI on the
primary endpoint includes 0: yes in 3 of 4 cells, no in RLHFlow (a significant loss).

## Three plausible reasons it failed
1. **The count, not the ranking (DIAG.json).**
   - **The estimate is far off.** C4.U's cross-group posterior estimates an error prevalence of .176 / .177 / .201 /
     .850. The true error share of the included evaluated steps is .401.
   - **What the flags do (RESULTS.json).** Under that estimate it flags .44 / .43 / .49 / 2.14 steps per true error.
     AUTO+GAP flags .66 / .67 / .61 / .56.
   - **Why the metric punishes it.** TNR falls to 24.2 / 21.7 / 23.0 in the first three cells (AUTO+GAP: 32.4 / 32.8
     / 25.9), and TPR to 12.6 on RLHFlow. A harmonic mean of TPR and TNR punishes that imbalance.
   - **Where the estimate is right.** On PRMBench it is close: .181 / .181 / .167 / .152 against a true share of .158.
2. **Little signal for the count to work with.**
   - **Ranking is no worse than the incumbent's.** C4.U − AUTO+GAP within-AUC, refit CI: +.040 [−.005, +.077] /
     −.004 [−.015, +.029] / +.031 [−.089, +.103] / −.008 [−.220, +.078]. All four include 0.
   - **But every arm is near chance.** Within-AUC is .47–.61 for every fused arm. The cross-group spectral fit
     estimates prevalence from agreement among weak group votes, which on this benchmark carry little information.
   - **RLHFlow's inverted PRM.** Its within-AUC is .185. This cell gives an estimate above .5, which the recipe has no
     label-switch guard against, by design.
3. **A small, unstable population.**
   - **Size.** 177 answers from 79 problems.
   - **Width.** Refit CIs of C4.U − AUTO+GAP on the official metric span 18–28 points in all four cells.
   - **Instability.** The number of groups at the full-data value holds in only 36–92% of draws (`refit_stability`).
   - So three of the four point losses cannot be separated from 0.

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (roster, lambda, readout, bank); the idea stays open

The failure sits in one component: the posterior prevalence behind the per-answer count. Its ranking is level with
the incumbent's, so the label-free fusion direction is not closed by this check. No gain was observed in this
development check.

## What would reopen it
A label-free count whose prevalence estimate tracks the true error share where the frozen one does not. The concrete
check: in `DIAG.json`, Socratic Qwen-72B, PURE and RLHFlow (true share .343) and the four Hard2Verify cells (.401).
Run as a new recipe id under a pre-declared protocol, with PRMBench parity kept.

**Source files:**
- `RESULTS.json`: rows, fixed and refit CIs, `refit_stability`.
- `FIXED.json` and `fixed/*.npz`: fixed fits and PRM draw rows.
- `refit/hard2verify__*.npz`: per-draw refits.
- `DIAG.json`: labelled prevalence diagnostic, from `diag.py`.
- `PARITY.json`: 1,565 checks, max diff 1.9e-7.
- Commands: `python run.py fixed`, `python run.py refit --workers 12`, `python run.py summarize`, `python diag.py`.
- Checked: 4 of 4 Hard2Verify cells; 177 of 177 evaluated answers in each; fits on all 181 / 181 / 182 / 200 scored
  answers.

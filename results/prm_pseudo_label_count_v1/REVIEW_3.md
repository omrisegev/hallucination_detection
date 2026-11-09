# REVIEW 3: analysis (red team)

**What was checked**
- **Inputs:** `RESULTS_stage1.json`, `RESULTS_stage2.json`, `stage1.log` (80/80 gates) and `stage2.log`.
- **Per-answer arrays:** `cache/*__stage1.npz`.
- **Text:** the HISTORY.md Step 528 text for Stages B-D.
- **Figures:** 04-10, regenerated with `python plot.py` and inspected.

**Method**
- **Probe scripts** (throwaway): `/private/tmp/claude-501/rev3/redteam_prmb.py` (output in `prmb.txt`) and `redteam_pb.py`.
- **Independent paths:**
  - my own posterior, rounding and top-k code;
  - PRMBench scored through the official `prmbench_evaluate` path (`E.official`), not the count-based path that stage1 uses;
  - my own ProcessBench F1;
  - my own group bootstrap (a different resampler, seed 777, 300 draws, with and without refitting HW).
- **Labels:** used here only to score and to run the tests below.

## Claims

| # | CLAIM (HISTORY Step 528) | VERDICT | EVIDENCE |
|---|---|---|---|
| 1a | PRMBench: NC-HW is significantly below frozen C4.U in 4/4 PRMs (refit bootstrap; -1.55 / -1.17 / -1.47 / -7.42). | **CONFIRMED** | **(A) Recompute.** My own k equals the stage1 k on all 6,969 answers in every PRM. The official evaluator gives NC-HW - C4.U = -1.55 / -1.17 / -1.47 / -7.42, the JSON values exactly.<br>**My own bootstrap, refitting HW:** [-1.97, -1.05], [-1.56, -0.80], [-1.90, -1.05], [-8.02, -6.84].<br>**JSON refit:** [-1.95, -1.17], [-1.54, -0.85], [-1.92, -1.06], [-8.05, -6.72].<br>Refitting the student and g as well cannot close the gap: in Stage D, refitting everything on 25-50% of the groups moves the score by at most 0.4.<br>**(B) Coverage:** 6,969 of 6,969 answers evaluated; 83,371 of 94,203 steps are scored (the 758 control answers are not).<br>**Caveat:** at RLHFlow, NC-HW is identical to PRM-raw (HW fit on the boundary; all four contrasts equal -7.42). So the -7.42 is the effect of the uncorrected PRM count, not of a noise correction. |
| 1b | NC-HW is above the PRM alone in 4/4 (+4.4 / +3.2 / +3.2 / +6.0). | **CONFIRMED, interpretation needs a qualifier** | The official evaluator gives +4.40 / +3.23 / +3.15 / +6.04. The frozen CIs exclude 0 in 4/4; there is no refit interval for this contrast.<br>**Decomposition** (shares one C4.U rank): +4.40 = +3.80 from the count correction (NC-HW - PRM-raw) + 0.60 from the rank (PRM-raw - native); +3.23 = 2.26 + 0.97; +3.15 = 2.06 + 1.10; +6.04 = **0 + 6.04**. At RLHFlow the whole gain comes from the C4.U rank, none from the correction. |
| 2a | PRMBench: CONST nearly ties C4.U. | **PARTLY TRUE** | CONST - C4.U = -0.19 [-0.49, +0.12] and +0.13 [-0.18, +0.42]: ties at Qwen-7B and Qwen-72B. But -0.68 [-0.98, -0.37] at PURE and -2.53 [-2.94, -2.13] at RLHFlow are significantly below.<br>CONST is k = 2 at both Qwen PRMs, which is exactly the existing K2 rule; k = 3 at PURE and k = 1 at RLHFlow. |
| 2b | CONST has the lowest count MAE (.77-1.09). | **FALSE in 2 of 4** | MAE values: PURE: C4.U .965 < CONST 1.091. RLHFlow: C4.U .933 < CONST 1.046. CONST is lowest only at Qwen-7B (.769 against C4.U 1.030) and Qwen-72B (.769 against .979).<br>**Is the MAE comparison fair?** Yes: every arm uses the same step set (flags on keep steps of evaluated answers, against true errors on keep steps). Including the 758 control answers (true 0, flagged 0 by every arm) dilutes every MAE by about 11% but does not change the ranking: on non-control answers only, NC-HW / C4.U / CONST = 1.317 / 1.156 / .863 at Qwen-7B and 1.441 / 1.082 / 1.224 at PURE. |
| 3a | Truth check: HW over-estimates psi on PRMBench by +.13 / +.13 / +.21 / +.82. | **One number wrong** | The JSON psi_err is .139 / .126 / .205 / .821, so the first value is **+.14**. The true psi is .305 / .386 / .363 / .179. The +.82 is the boundary fit (psi = .999999), not an estimate.<br>Not mentioned in the text: the b check also fails in 3 of 4 (b_err +.027 / **+.033 / +.049 / -.034** against the .03 tolerance). |
| 3b | The discriminator says "dependence" on PRMBench and "position effect" on ProcessBench Qwen. | **"Dependence" holds, but by a direct test, not the discriminator; "position effect" on ProcessBench Qwen is REFUTED** | **(C) Direct test with labels.** Within the true class, P(V = 1) rises steeply with the out-of-fold telemetry score s, and stays that way inside every position third:<br>- PRMBench Qwen-7B, true error steps: P(V = 1) by s quintile .09 / .18 / .28 / .41 / .56; in each third, bottom-20% vs top-20% s = .04 vs .45, .09 vs .52, .11 vs .60. True correct steps: .002 → .159.<br>- **ProcessBench Qwen-7B** (labelled steps), true error steps: .35 / .54 / .72 / .87 / .93, and per third .33 vs .92, .37 vs .93, .29 vs .93.<br>- **ProcessBench Qwen-72B:** .56 → .99.<br>- The same pattern holds in all 7 estimable cells.<br>So V and s depend on each other given Y in every cell, ProcessBench Qwen included. The discriminator's sign is therefore not diagnostic: dependence is present even where psi_HW < psi_true (ProcessBench Qwen-72B, -.14).<br>At ProcessBench Qwen-7B the error is -.017, within noise, and the fit is on the boundary. The ProcessBench psi_true counts first errors only (REVIEW_2 #7).<br>This also corrects my REVIEW_2 #1: telemetry with a position effect may also be present, but it is not needed to explain the data, because dependence given Y is directly measured. |
| 4a | ProcessBench: NC-HW's "no error" share is near the truth (36.3 / 31.4 / 42.7% vs 34.7%). | **Numbers TRUE; implication misleading** | The share being close does not make the gate accurate.<br>- **NC-HW says "no error" on almost the same answers as the PRM**: 34.9 of its 36.3% are answers where the PRM also says "no error" (Qwen-72B: 30.2 of 31.4%; PURE: 42.7 of 42.7%).<br>- **It is less accurate than the PRM on correct answers:** on truly correct answers it says "no error" 82.2 / 80.3 / 79.7%, against 88.7 / 86.0 / 83.5% for the PRM. On erroneous answers it says "no error" 12.0 / 5.4 / 23.1% against 13.8 / 5.4 / 29.2%.<br>- **The PRM's own share is also near the truth:** 39.8 / 33.3 / 48.0%.<br>- **Coverage:** 3,400 of 3,400 answers (2,221 erroneous, 1,179 correct); my own F1 matches the JSON to 2 decimals for all 5 arms checked. |
| 4b | Its F1 is below the PRM alone by -5.8 / -6.2 / -8.1. | **CONFIRMED** | -5.78 [-7.10, -4.40], -6.18 [-7.36, -5.10], -8.08 [-10.87, -5.50]. These intervals are from the frozen bootstrap `PB.boot`; ProcessBench has no refit bootstrap. |
| 4c | The gate-plus-C4.U-count arm is worse, so location is the weak part. | **Supported, but by a different comparison; the gate is also weaker** | The gate arm and NC-HW have the same gate, so their difference only shows that C4.U's count is a worse location than NC-HW's count. The clean location test is PRM-raw vs the PRM: same gate (identical "no error" sets), but the first flag comes from the C4.U top-k: -3.26 / -2.56 / -9.96 F1. Even with a perfect gate, C4.U's location loses to the PRM: ORACLE 72.18 / 76.41 / 50.91 against PRM native 72.94 / 78.20 / 52.58.<br>The gate and count change adds -2.53 / -3.61 / +1.88 (NC-HW - PRM-raw), so in the Qwen cells about half the loss is the gate. |
| 5 | PRMBench categories: NC-HW beats C4.U only in MS, which has no errors. Is that a win by construction? | **Yes, by construction; "only" is false at PURE** | **(C) Math check.** The MS score is 100 x F1 of the valid steps (`evaluate_collection.py:294-295`). The MS answers have 2,241 steps and 0 true errors, so with a flag rate f, MS = 100·2(1-f)/(2-f), which falls as f rises. This reproduces the JSON exactly: NC-HW f = .036 gives 98.18, C4.U f = .183 gives 89.90 (Qwen-7B). Any arm that flags less wins MS; the PRM alone (f = .003) scores 99.87.<br>The "Sensitivity" group beats C4.U only because it contains MS.<br>**Exception:** at PURE, NC-HW also beats C4.U in ES (70.14 vs 69.51). |
| 6 | Stage D: 25% of the question groups gives the same NC-HW score (3/3 estimable PRMBench PRMs). | **Numbers TRUE; the test is nearly empty** | **(C) Sensitivity check.** The NC-HW score barely moves when psi or eta is changed by hand:<br>- psi ±.10: 69.66 / 69.64 against 69.89 (Qwen-7B); 70.94 / 71.17 against 71.40 (Qwen-72B); 67.91 / 68.35 against 68.47 (PURE).<br>- eta ±.01: changes of at most 0.1.<br>- Every psi ±.10 value stays inside the full-data interval (69.25-70.55, 70.77-72.07, 67.88-69.04). HW's actual psi error against the truth is +.13 to +.21.<br>So the criterion passes whether or not the estimator is stable or right. At RLHFlow the score does not depend on psi at all (boundary fit).<br>"A limited part of the cell suffices" is supported only in the weak sense that PRMScore is flat in psi. |

## Findings

| # | finding | severity | evidence | suggested fix |
|---|---|---|---|---|
| 1 | **The ProcessBench "position effect" reading is refuted, and the discriminator itself is not diagnostic.** Labels show strong dependence of V on s within the true class, and within each position third, in all 7 cells, including ProcessBench Qwen. | BLOCKING (for the text to Omri) | Claim 3b. | Replace the discriminator sentence with: "With labels, the PRM vote and the telemetry score depend on each other given the true label, in every cell and within position thirds. That is the assumption the method rests on, and it fails everywhere. The pre-declared sign test did not identify this (ProcessBench Qwen-72B: dependence with psi_HW < psi_true)." Keep the discriminator in the JSON as registered. |
| 2 | **"CONST has the lowest count MAE" is false at PURE and RLHFlow; "nearly ties C4.U" holds only at the two Qwen PRMs.** | IMPORTANT | Claims 2a and 2b. | Say: "At Qwen-7B and Qwen-72B a constant k = 2 (the K2 rule) ties C4.U and has the lowest MAE. At PURE and RLHFlow, C4.U is significantly better and has a lower MAE." |
| 3 | **"No-error share near the truth" presents a matching share as accuracy.** NC-HW's gate is almost a subset of the PRM's gate and is worse on correct answers by 6.5 / 5.7 / 3.8 points. | IMPORTANT | Claim 4a. | Report accuracy on correct answers and on erroneous answers next to the share. Say that the gate is no better than the PRM's own gate. |
| 4 | **The RLHFlow rows describe the PRM's own count, not a correction.** NC-HW, A-EB, A-SHUF and PRM-raw are identical there, so the +6.0 "above the PRM alone" is the C4.U-rank effect, and the -7.42 is the cost of the uncorrected count. | IMPORTANT | Claims 1a and 1b; the JSON rows are identical (60.46). | Footnote in HISTORY and figure 04: "RLHFlow: HW on the boundary; NC-HW = PRM-raw by construction". |
| 5 | **The Stage D conclusion over-reads a flat metric.** | IMPORTANT | Claim 6. | Report Stage D as "the score is insensitive to psi (±.10 moves it less than 0.5)". If the question is whether limited data recovers the estimator, check psi, eta and b stability or the per-answer k at 25% against the full data. |
| 6 | **Figures 05 and 06 mix in the PRMBench control answers.** Every arm shows "0 flags / 0 errors" on the 758 control answers (10.9% of answers). So C4.U's 0-flag point in figure 05 (true errors about 0) and its 11% "no flag" share in figure 06 are mostly the controls, which makes C4.U look calibrated at 0 and near the truth line. 10.9 of the 13.4-point truth line in figure 06 is structural. | IMPORTANT (figures) | C4.U's no-flag share is 11.1 / 10.9 / 10.9 / 11.0%, against 10.9% control answers (`RESULTS_stage1.json`). | Exclude the control answers from figures 05 and 06 (non-control truth no-flag share = (13.4-10.9)/89.1 = 2.8%), or draw them separately. Add CONST to figure 05: it has the lowest MAE at two PRMs and is not drawn. |
| 7 | **Two numbers in HISTORY.** The psi error is +.14, not +.13 (Qwen-7B: .139). +3.15 printed as "+3.2" is borderline. The failure of the b check (3 of 4 outside .03) is not mentioned. | MINOR | Claim 3a. | Correct the psi value and add the b check result. |
| 8 | **Figure 04 says "95% paired bootstrap" but plots the frozen bootstrap.** The protocol's interval for NC-HW and A-EB vs C4.U is the refit one. The two are nearly identical here (for example [-1.99, -1.10] frozen against [-1.95, -1.17] refit at Qwen-7B), so no conclusion changes. | MINOR | `plot_stage1.py:31` reads `bootstrap`, not `refit_bootstrap`. | Plot the refit interval for NC-HW and A-EB, or label the plotted one "frozen bootstrap". |
| 9 | **The categories sentence.** "Only in MS" is false at PURE (ES +0.62). | MINOR | Claim 5. | "Only in MS (no errors; wins by flagging less, by construction), plus ES at PURE (+0.6)." |
| 10 | **Figure 09's psi panel puts the ProcessBench first-error psi on the same axes as PRMBench,** with no mark that it is indicative only. | MINOR | `09_estimates_vs_truth.png`. | Use hollow markers or a note for ProcessBench. |
| 11 | **NC-HW's k tracks the true count better than C4.U's, yet scores lower.** The allocation is real: corr(k, true count) on non-control answers is .25 / .30 / .24 against C4.U .14 / .19 / .11. Permuting NC-HW's k across answers costs 2.3 / 3.0 / 1.9 points. The loss against C4.U therefore comes from the distribution of k (more zeros, more spread), not from a lack of per-answer information. A constant k = 2 beating a permuted C4.U k (71.25 against 69.75) shows that PRMScore penalizes spread in k. | (insight, no defect) | `prmb.txt`, count-permutation null and correlations. | Worth one sentence to Omri: the count signal exists, but PRMScore rewards a tight k distribution near the benchmark's built-in prior. |

**Other checks**
- **Remaining HISTORY numbers match the JSON:**
  - Stage B: .245 / .213 / .173.
  - PRM-raw contrasts: +3.8 / +2.3 / +2.1 / 0.
  - ProcessBench: F1 67.2 / 72.0 / 44.5; C4.U no-error share 0.1-0.3%.
  - Categories: MS +4 to +8.
  - Stage D: 3/3; RLHFlow 0 fits.
- **Significance claims:** the only "significant" claim (1a) uses the refit bootstrap, as required. The ProcessBench contrasts have only the frozen bootstrap and are not called significant in the text.

## Resolution (Claude, 2026-11-09)

I re-checked the three central findings myself:
- the within-label dependence: PRMBench Qwen-7B .09 -> .56, ProcessBench Qwen-72B .56 -> .99;
- the ProcessBench correct-answer accuracy from the JSON: 82.5 / 81.4 / 81.0 vs 89.0 / 86.7 / 84.5. These are subset-mean
  values; your 80.3-style numbers use a different average;
- the count correlation on answers with a scored step, Qwen-7B: NC-HW .251, C4.U .141.

| # | resolution |
|---|---|
| 1 | **Accepted.** HISTORY and the report now say: the assumption fails in every cell (direct within-label test); the pre-declared sign test was not diagnostic. The ProcessBench "position effect" line is removed. |
| 2 | **Accepted.** CONST ties C4.U only at the two Qwen PRMs (k = 2, the K2 rule) and has the lowest MAE only there. |
| 3 | **Accepted.** The ProcessBench gate is described as near the truth in total, mostly the PRM's own gate, and worse on correct answers. |
| 4 | **Accepted.** The clean location test (PRM-raw vs PRM: -3.3 / -2.6 / -10.0) is reported. |
| 5 | **Accepted.** RLHFlow: NC-HW equals the uncorrected PRM count (boundary fit). |
| 6 | **Fixed.** Figures 05 and 06 now use only answers with at least one scored step; `n_scored` is saved by stage1. A rerun of stage1 left every score identical (max change 0.0). CONST was added to figure 05. |
| 7 | **Fixed** (+.14; the b check failing in 3 of 4 is mentioned). |
| 8 | **Fixed.** Figure 04's title names the frozen bootstrap and points to the refit intervals. |
| 9 | **Fixed.** "MS and, at PURE, ES (+0.6)"; MS is a win by construction. |
| 10 | **Fixed.** Figure 09 marks ProcessBench psi as first-error only. |
| 11 | **Reported** to Omri (HISTORY, NEGATIVE_RESULT, REPORT). |
| Stage D | **Reported** as a weak test, because PRMScore is flat in psi. |

# Negative result: a moment-estimated Markov chain inside the estimation (stage 3) on C10 and C13

**Hypothesis (one sentence):** If the error indicator of an answer's steps is a 2-state Markov chain and the group votes are conditionally independent given it, then lambda = a - b follows from the lag moments of the carry's own group votes (C_L = lambda^L u u^T). The forward-backward posterior with the carry's emissions should then improve the count or the ranking without new fitting choices.

**Date / step:** 2026-11-06, Step 509 (approved plan, stage 3; Omri chose stage 3 before stage 4).

**Benchmark / population:** the evaluation rows of C10 / C13.
- PRMBench R1, 4 PRMs, true step error rate .158.
- Socratic R0, 4 PRMs, true step error rate .343.
- Paired bootstrap, 2000 draws, grouped by source problem on Socratic.

## Arms compared

PRMScore minus the carry, ordered Qwen-7B / Qwen-72B / PURE / RLHFlow (`RESULTS.json`). Bold means the 95% CI excludes 0. The lambda estimator is the permutation-corrected one with tau = 1. The softened tau gives identical numbers (tau = 1/DEFF equals 1 to within 0.3% in every cell, by construction: see the corrections below). Plain lambda gives the same picture except for the single win: C13 Socratic Qwen-7B RANK falls from +1.08 [.58, 1.58] to +0.17 [−.30, .63].

> **Corrections (Step 510 addendum, `addendum/ADDENDUM_HE.md`, after a three-agent audit):**
> - **The validity test is not calibrated.** Under a true chain with GAP votes the corrected statistic is biased: −.008 ± .010 PRMBench-like, −.021 ± .017 Socratic-like. Robust rejections (CI excludes 0 and |z| > 2 against that band) are **12/16**, not 15/16.
> - **DEFF ≈ 1 is algebraic, not a data property.**
>   - At the fixed point of `rank_one_offdiag`, R_off·u = 0.
>   - The naive-Bayes weights are nearly parallel to u (cos .97–.998).
>   - The residual itself reaches 20% of the variance.
>   - The plan's literal tau = DEFF/K was run in the addendum and hurts almost everywhere.
> - **Socratic lambda = .64** (C10 Qwen-7B votes, and the labels) is the clip at the branch end, not an estimate.
> - **pi_1 was clipped to [0, 1].** Flooring it at .01 barely changes anything.
> - **The off-diagonal-only lambda** (.33–.39 on PRMBench) was computed but not run here. The addendum runs it: RANK still loses −1.3 to −3.7 on PRMBench.
> - **The naive-fill comparison the plan required was missing.** The addendum adds it, together with simple asymmetric flag rules and count-matched controls.
>   - **Forward run extension** beats the carry on Socratic for C10: +2.70 / +1.84 / +1.35 (Qwen-72B / PURE / RLHFlow).
>   - **Against the same count taken by the carry ranking,** it gains +1.73 / +2.53 / +0.97 there. So most of that gain is location.
>   - **On PRMBench** it loses everywhere.

| arm | what it is | PRMBench R1 | Socratic R0 | vs reference |
|---|---|---|---|---|
| reference: C10 | carry 1 | 71.47, 73.06, 69.93, 67.20 | 72.69, 60.14, 67.38, 55.87 | — |
| reference: C13 | carry 2 | 70.94, 71.39, 69.52, 65.70 | 69.08, 59.87, 67.21, 42.64 | — |
| C10 HMM COUNT | k = round(sum q), C10 ranking | +0.11, **−0.21**, +0.10, −0.08 | +0.31, **+0.39**, +0.16, **−1.07** | 1 win / 2 losses / 5 n.s. |
| C10 HMM RANK | rank by q, C10 count | **−1.31, −1.39, −1.38, −3.60** | **−2.58**, −0.35, **−0.47, −4.97** | 0 wins / 7 losses / 1 n.s. |
| C13 HMM COUNT | k = round(sum q), C13 ranking | −0.04, +0.01, +0.18, **−0.45** | **−0.78**, +0.16, +0.05, **+0.18** | 1 win / 2 losses / 5 n.s. |
| C13 HMM RANK | rank by q, C13 count | **−0.55, −0.57, −0.42, −3.21** | **+1.08**, −0.22, **−0.51**, −0.19 | 1 win / 5 losses / 2 n.s. |
| context: EM-HMM RANK on C10 | Step 494's estimator on C10's emissions | **−1.27, −1.36, −1.35, −4.35** | **−1.96, −0.57, −0.73, −5.23** | 0 wins / 8 losses |
| simple control: step position (labelled) | later step ranks higher, C10 count | −12.95, −15.76, −12.54, −12.45 | −5.78, −0.09, −7.03, −1.07 | below C10 in 7 of 8 cells |

## Three plausible reasons it failed

1. **The votes violate the model's conditional independence across steps.**
   - **On PRMBench:** vote lag-1 dependence (~.44) exceeds the labels' (.29), so lambda is overestimated and the ranking is smoothed too much. The cause is that telemetry channels are smooth in time even given the label.
   - **The label-free validity test rejects the chain:** the CI excludes 0 in 15 of 16 carry-cells (C_2 against lambda C_1, corrected version). After calibrating against the test's own bias under a true chain, the rejection is robust in 12 of 16 (see corrections). The cell whose CI includes 0 (C13 PRMBench RLHFlow) still loses −3.21 under RANK.
2. **The labels themselves are not a stationary chain.**
   - **The permutation null on the true labels is nearly 0** (.022 / .008), against .057 / .123 for a chain with the same lag-1 correlation. Almost every answer has an error: 2.8% / 0.2% are clean.
   - **Consequence:** lambda from transitions (.29 / .38) and lambda from the corrected lag profile (.34 / .64) disagree.
   - **In simulation the permutation correction does remove the GAP artifact** on Socratic-like chains (.389 vs true .38, plain .317). It cannot repair a misspecified process.
3. **The softening and the first-step prevalence carry no information here.**
   - **DEFF from the C_0 residual is 0.997–1.002 in every cell.** This is forced by the algebra: R_off·u = 0 at the fit's fixed point, and the weights are nearly parallel to u. It is not because the residual is small. So tau cannot be estimated this way.
   - **The first-step prevalence is estimated at 0 in 5 of 8 C10 cells,** and above the overall rate in both RLHFlow cells. So the HMM does not use the position signal that, by itself, ties C10 on Socratic Qwen-72B.

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (moment-lambda, stationary chain, binary group-vote emissions, both readouts); the idea stays open

**The count side behaves as the theory predicts:** marginal moments are unchanged, so the count barely moves. **The ranking side fails** because the emission model and the chain model are both misspecified on these data, and the label-free validity test detects it.

## What would reopen it

- A temporal model matching the benchmarks' error process: a non-stationary chain with position-dependent pi_t, or an absorbing "from the first error on" chain for Socratic.
- Emissions that model the channels' own temporal smoothness, e.g. a continuous HMM on the group scores with an AR term.
- A tau estimated from the cross-step residual C_1 − lambda u u^T instead of C_0.

Each needs its own validity check before it reaches PRMScore.

**Source files:** `markov.py`, `test_markov.py`, `sim.py`, `run.py`, `label_chain_check.py`, `plot.py`, `RESULTS.json`, `SIM.json`, `LABEL_CHAIN.json`, `run.log`, `sim.log`, `01_lag_profiles.png`, `02_lambda.png`, `03_arms.png`, `04_reliability.png`.

These come from `python run.py` (8 cells × 2 carries) and `python sim.py` (12 conditions × 8 replications). C10 and C13 parity is asserted 8/8 against both RESULTS.json files, and HMM-to-carry posterior parity holds to < 1e-9.

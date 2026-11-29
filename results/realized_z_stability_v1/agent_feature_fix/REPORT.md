# Feature fix for chosen_surprisal, realized_z, realized_drv (agent study, 2026-11-29)

**Summary.** The three features have a common early-step bias. Correct steps 0-1 get high values (realized_z has a peak at step 1, which comes from the step-0 despike). On PB this bias causes false early flags.
The fix: answer-z each feature, then subtract the pool median of that answer-z at each step position. This is label-free and done on CPU (T1).
On the frozen test, T1 gives PRMScore +0.73 [+0.37, +1.12] and PB macro SLA +1.59 [-0.43, +3.62]. PRMBench improves. PB does not get worse and its point estimate goes up.
At the fusion-input scale, (a) goes up for all three features on both benchmarks. (b) goes up on PRMBench. On PB, (b) goes up only for chosen_surprisal. realized_z on PB stays weak (about .55) under every step-level transform I tried. I think this is a property of the data: PB errors are not "surprising beyond entropy". It is not a readout bug.

## Setup
- Data: `STEPS_{processbench,prmbench}_{C,V6,V7,V8}.npz`, SPLIT.json dev/test. PB: 1695 dev / 1705 test answers. PRMB: 3499 / 3470.
- Metrics: (a) position x log-ntok-tercile stratified AUC (`calib.sauc`). I report it on the raw scale and on the R0 (answer-z) scale that fusion sees. (b) within-answer AUC, first error vs all other steps (`calib_within.within_auc`). (c) method of record R0 -> L-SML (fit on the pool) -> GAP, with a paired clustered bootstrap (2000 draws, `ssl_stages.Boot`) vs Top10.
- Parity: base reproduces PRMScore 68.05 and PB SLA 38.69 on test. PB avg F1 = 0 in every arm because there is no gate.
- Selection: synthetic V6-V8 dev plus real dev only. Before the test run I declared T1 as primary because it applies one rule to all three features and is best on synthetic fused within-AUC. Each frozen candidate was scored on test once.
- Search budget: about 35 transform variants screened on (a)/(b) on dev, 18 fused configurations on real dev, 6 on synthetic fused, and **6 frozen candidates on test**.

## Diagnosis (dev; Fig 1)
- Mean answer-z on PB correct steps at step 0: chosen_surprisal +.76, realized_drv +.73. At step 7 both are about -.39. On PRMB at step 0: +.39 / +.19.
- realized_z on correct steps at step 1: +.81 on PB and +.77 on PRMB. The despike replaces step 0 with the mean, so the start-of-answer peak moves to step 1.
- Effect on PB fusion: 24.7% of erroneous PB dev answers get their first flag at step 0. Only 11.8% of them have their gold error at step 0.
- realized_z on PB (dev, (b)): the Qwen2.5-Math generator family gives .50. Llama gives .63. Correlation with log ntok on correct steps is about 0, so the "sqrt(n) x sign of excess" length hypothesis is not supported. At steps 5 and later, PB first errors have *lower* realized_z than correct steps at the same position (-.37 vs -.10 at step 6). PRMB errors are higher at every position. Excess surprisal therefore has a benchmark-dependent sign, and no label-free step transform can correct a sign flip.
- Redundancy: on PB correct steps, the R0 correlation of chosen_surprisal with realized_drv is .89 (PRMB .77).

## Candidates (all label-free at application)
| id | transform |
|---|---|
| T1 | cs, rz, rd: answer-z, then subtract the pool median per step position (cap 9) |
| T1b | T1 with the median table frozen on the DEV pool, applied to test |
| T2 | T1 on cs and rd only; rz unchanged |
| T3 | T1 for positions 0-2 only |
| T4 | rz := az(rz) + az(reconstruction). Reconstruction = sqrt(n)(mean surprisal - mean q15_H1)/sqrt(mean q15_VE1 + .01), from step means |
| T5 | extension: T1 on all 13 non-digit channels |

## Fused result (c): delta vs Top10 [95% CI] (Fig 2)
| cand | PB SLA dev | PB SLA test | PRMScore dev | PRMScore test |
|---|---|---|---|---|
| base | 38.23 | 38.69 | 68.33 | 68.05 |
| **T1** | +1.22 [-0.37, +2.87] | **+1.59 [-0.43, +3.62]** | +0.50 [+0.13, +0.84] | **+0.73 [+0.37, +1.12]** |
| T1b | - | +1.78 [-0.29, +3.80] | - | +0.74 [+0.37, +1.13] |
| T2 | +1.64 [+0.21, +3.19] | +1.69 [-0.26, +3.69] | +0.28 [-0.10, +0.63] | +0.61 [+0.27, +0.98] |
| T3 | +0.69 [-0.52, +1.95] | +1.85 [+0.15, +3.56] | +0.22 [+0.03, +0.41] | +0.57 [+0.24, +0.93] |
| T4 | -1.71 [-2.90, -0.56] | -1.95 [-3.35, -0.65] | -0.20 [-0.47, +0.08] | +0.36 [+0.10, +0.64] |
| T5 | +1.46 [-0.24, +3.22] | +1.46 [-0.78, +3.77] | +0.03 [-0.32, +0.36] | +0.40 [+0.10, +0.70] |

- T3 is the only candidate whose test CIs exclude 0 on both benchmarks. Its dev PB result was weak (+0.69), and choosing it now would be post-hoc. I do not promote it.
- Fused within-AUC goes down slightly on PB (T1 test .729 -> .724) and up on PRMB (.791 -> .797). PB SLA depends on the first flag only, not on the full ranking.

## Per-feature metrics, test (dev in FINAL_EVAL.json; Fig 3). Format: (a) raw / (a) R0 / (b)
| bench | feature | base | T1 |
|---|---|---|---|
| PB | chosen_surprisal | .709 / .627 / .677 | .627 / .639 / .680 |
| PB | realized_z | .527 / .525 / .593 | .525 / .555 / .573 |
| PB | realized_drv | .655 / .593 / .660 | .593 / .608 / .649 |
| PRMB | chosen_surprisal | .842 / .798 / .750 | .798 / .799 / .758 |
| PRMB | realized_z | .703 / .702 / .724 | .702 / .730 / .736 |
| PRMB | realized_drv | .819 / .786 / .780 | .786 / .795 / .784 |
| PB | T4 realized_z | | .528 / .531 / .584 |
| PRMB | T4 realized_z | | .757 / .758 / .741 |

- By construction, the T1 output has the same (a)-raw as base after answer-z, because a per-position shift is constant inside each stratum. The (a)-R0 gain comes from re-standardizing after the shift.
- The (a)-raw drop (.709 -> .627) is the answer-z step and not the fix. R0 removes the answer level in base too.
- On PB, (b) falls for realized_z (.593 -> .573) and realized_drv (.660 -> .649). PB (b) is position-biased: first errors are early and the negatives include later post-error steps, so a feature that falls with position gets credit. Removing the early bias takes away that credit.
- **Criterion check (T1):** (a)-R0 improves for 3/3 features on both benchmarks, on dev and on test. (b) improves for 3/3 on PRMB and 1/3 on PB test. Fusion is not hurt: PRMB is significant, PB has a positive point estimate and its CI includes 0. I would call this a partial win: it works for chosen_surprisal and is mixed for rz/rd on PB.

## Mechanisms
- PB, T1 test: answers with a first flag at step 0 go from 25.0% to 17.4%. Early-wrong flags go from 35.7% to 30.6%, exact from 35.9% to 37.1%, late from 28.4% to 32.3%. Most of the removed early false flags become late flags, and only a small part becomes exact hits. PB gains are therefore small and noisy.
- PRMB: T1 changes the L-SML partition from K=7 groups to K=4, on dev and on test. T3 changes it only on test. Part of the PRMB gain may come from this grouping change and not from the features themselves. T5 keeps K=7 and gains less (+0.40). The grouping is fragile, so watch it.
- T4 shows that a better standalone feature can still lose in fusion. Its realized_z gets (a) .70 -> .76 and (b) .72 -> .74 on PRMB, but PB SLA drops by 1.95 (CI excludes 0). The reconstruction has no despike, so the step-0 peak comes back (PB first flags at step 0: 25.0% -> 27.4%), and it is more correlated with chosen_surprisal, which raises the L-SML weight on rz from .23 to .27. This matches the earlier lesson that correlation is read as accuracy.
- Other dev screens, not promoted: entropy residualization (cs or rd on q15_H1) gave PRMB dev -0.49 / -0.58 with CIs excluding 0. Onset/innovation and position x length centering lowered (b). Exceedance counts were below Top10.
- The pool-median rule uses the scored pool (transductive and unlabeled). The frozen dev table (T1b) gives the same result, so it can run per answer with a fixed table.

## Proposal (token level, not done here)
- realized_z: drop the step-0 despike and use one position-aware null instead: subtract the per-token-position expected excess, estimated without labels from unlabeled answers. Also test an answer-centered null, sum(excess - answer mean excess)/sqrt(sum VE), with the exact top-50 entropy. My step-mean version of the answer-centered null only had a top-15 entropy proxy (correlation .66-.78 with stored realized_z) and lowered (b) on PB (.58 -> .54), so this needs exact token sums.
- realized_drv: the EMA16 starts at x[0] and carries across step boundaries. Reset the EMA at the answer start using a warm-up, or exclude the first ~16 tokens, then recompute. This should remove the step-0/1 peak at the source.

## Files
`results/realized_z_stability_v1/agent_feature_fix/`: `transforms.py` (all transforms), `final_eval.py` -> `FINAL_EVAL.json`/`final_eval.log`, `screen*.py` -> `SCREEN_DEV.json`, `fused_dev*.py` (dev logs in this report), `syn_fused.py` -> `SYN_FUSED_WITHIN.json`, `figs.py`, fig1-3. `common.py` writes a 750 MB cache `_pools.pkl`. I deleted it; do not commit it.

### Figure takeaways
- Fig 1 (position profile): base correct-step values fall from step 0 (PB cs/rd +.75) or peak at step 1 (rz). After centering, the correct-step curves are flat near 0 and errors stay above them, except PB realized_z at steps 4 and later.
- Fig 2 (fused deltas): the position-centering family (T1, T1b, T2, T3, T5) is positive on PRMB test, and on PB its point estimates are positive. Only T4 is harmful on PB, on dev and test.
- Fig 3 (feature AUC, test): T1 raises (a) on the fusion-input scale for all six bars. (b) falls for PB realized_z and realized_drv.

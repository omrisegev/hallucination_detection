# Token-level fixes for chosen_surprisal, realized_z, realized_drv (2026-11-30)

**Summary.** I rebuilt the three features from the per-token telemetry with two label-free fixes.
(a) A position null: subtract the pool's mean token value at the same position (within the step x within the answer).
(b) An EMA warm-up for realized_drv: ignore rises in the first 16 tokens of the answer.
The position null (a) is the useful part. It raises realized_z's position-matched AUC on test from .525 to .582 on PB and from .702 to .755 on PRMB. It also removes the late-step sign flip on PB. That is the first transform in this study that moves PB realized_z.
In fusion, (a) stacks with T1 on PRMBench. Test PRMScore vs T1: a_pos+T1 +0.24 [-0.01, +0.48], and +0.26 [+0.04, +0.47] with the dev-frozen table.
On PB macro SLA, (a) adds nothing over T1 (-0.02 [-1.44, +1.34]). PB F1 under the true-pi gate improves by +1.62 [+0.50, +2.86].
(b) improves realized_drv on its own but adds nothing in fusion on top of T1.
The PB vs PRMB gap for realized_z does not shrink: it is .18 before and .17 after.

## Data and parity
- Raw per-token telemetry of the C runs (standalone Qwen2.5-Math-7B-Instruct, teacher-forced): Drive
  `cluster_results/ssl_one_experiment_v1/aircc/runs/{processbench_C/external_telemetry.pkl, prmbench_C/prmbench_telemetry.pkl}`.
  These files are NOT on AIRCC cycle4, which only has the synthetic V6-V8 runs. I restored them to the PC
  (`hd_collection_data/ssl_one_experiment_v1/raw_C/`), so all compute ran on the PC (CPU, no GPU, no new inference).
- `tok_extract.py` writes compact token files `hd_collection_data/ssl_one_experiment_v1/tokens/TOK_<bench>_C.npz` (not committed: PB 2.19M tokens, PRMB 2.58M).
  It uses the same mask1 and record order as `extract_steps.py`.
- Parity: rz, rd and cs Top10 rebuilt from tokens (`tl_lib.py`) match `STEPS_<bench>_C.npz` on **all** rows.
  Max abs diff: rz 6.7e-7 / 2.6e-7, rd 6e-8, cs 4.8e-7 (PB / PRMB).
- Bug caught: 3 PRMBench answers have overlapping step spans, and a token-to-one-step map got 88 rows wrong.
  The fix expands spans instead. The extract gate used `nanmax` and is now NaN-strict.
- Split and IDs: SPLIT.json dev/test, the same answer IDs as `ssl_one_experiment_v1/steps`. PB 1695/1705 answers, PRMB 3499/3470. Base parity: PRMScore 68.05 and PB SLA 38.69 on test (as in agent_feature_fix).

## Variants (all label-free; tables = mean token value per cell over the unlabeled scored pool, as T1; test also run with dev-fit tables)
| id | change |
|---|---|
| a_pos | cs token minus pool mean cs at (within-step bin x within-answer bin), then Top10. rz from excess surprisal minus the same-cell pool mean, with no despike. |
| a_pos_despike | a_pos with the bank's step-0 despike kept (ablation) |
| b_skip16 | realized_drv: EMA16 as the bank, with rises in the first 16 answer tokens set to 0 |
| c_b_skip16 | a_pos, plus b_skip16 applied to the a-corrected cs token series |
| +T1 | T1 (answer-z, then pool median per step position) applied on top |

Screened on dev only (11 variants, `SCREEN_DEV_*.json`). Dropped: token-frequency cells (a_tf), EMA start at the answer median, per-step EMA reset, and position-expected rise.
Freeze rule (`FROZEN.json`), declared before any test run: for (b), take the best mean of rd's R0 position-matched AUC and within-AUC over PB+PRMB dev.
Each frozen arm was scored on test once.
Mechanism (PB, all tokens): token surprisal is 1.66 at answer token 0 and falls to 0.46 by token 256; excess surprisal falls from 1.23 to 0.13. Early steps inherit these opening tokens.

## Per-feature, TEST. Format: position-matched AUC on the R0 (fusion-input) scale / within-answer AUC
| feature | bench | base | T1 | a_pos | a_pos+T1 | b_skip16 | c_b_skip16 | c+T1 |
|---|---|---|---|---|---|---|---|---|
| realized_z | PB | .525 / .593 | .555 / .573 | **.582** / .569 | .577 / .582 | = base | .582 / .569 | .577 / .582 |
| realized_z | PRMB | .702 / .724 | .730 / .736 | **.755** / .738 | .756 / .742 | = base | .755 / .738 | .756 / .742 |
| chosen_surprisal | PB | .627 / .677 | .639 / .680 | .629 / .684 | **.642 / .688** | = base | .629 / .684 | .642 / .688 |
| chosen_surprisal | PRMB | .798 / .750 | .799 / .758 | .804 / .766 | **.806 / .771** | = base | .804 / .766 | .806 / .771 |
| realized_drv | PB | .593 / .660 | .608 / .649 | = base | = T1 | .598 / .669 | .600 / **.672** | **.614** / .657 |
| realized_drv | PRMB | .786 / .780 | .795 / .784 | = base | = T1 | .797 / .799 | .805 / **.809** | **.807** / .799 |

Raw-scale position-matched AUC is in `FINAL_EVAL.json` (`a_raw`). Dev shows the same pattern (`final_eval.log`).
- Late-step sign flip, PB test (`SIGNFLIP_TEST.json`, answer-z means, errors vs correct):

  | | steps 2-4 | steps >=5 |
  |---|---|---|
  | base | +.24 vs +.05 | -.25 vs -.18 (flipped) |
  | a_pos | +.23 vs -.13 | +.30 vs +.28 (no flip, but no separation) |

  PRMB stays separated at every position.

## Fused (R0 -> L-SML (pool) -> GAP), delta [95% paired clustered bootstrap CI]
| arm | PRMScore test vs base | vs T1 | PRMScore dev vs T1 | PB SLA test vs base | vs T1 | PB SLA dev vs T1 |
|---|---|---|---|---|---|---|
| T1 | +0.73 [+0.37, +1.12] | - | - | +1.59 [-0.43, +3.62] | - | - |
| a_pos | +0.83 [+0.47, +1.20] | +0.10 [-0.15, +0.33] | -0.23 | +0.18 [-1.32, +1.71] | -1.41 [-3.29, +0.47] | -1.79 |
| **a_pos+T1** | +0.97 [+0.60, +1.36] | +0.24 [-0.01, +0.48] | +0.04 | +1.57 [-0.23, +3.35] | -0.02 [-1.44, +1.34] | +0.37 |
| a_pos+T1, dev table | +0.99 [+0.61, +1.39] | +0.26 [+0.04, +0.47] | - | +1.63 [-0.19, +3.42] | +0.04 [-1.37, +1.40] | - |
| a_pos_despike+T1 | +0.82 [+0.42, +1.25] | +0.08 [-0.15, +0.33] | +0.18 | +1.90 [-0.16, +4.15] | +0.31 [-0.71, +1.32] | +0.77 |
| b_skip16 | +0.16 [-0.22, +0.55] | -0.57 [-0.95, -0.19] | -0.32 | +0.23 [-0.08, +0.60] | -1.36 [-3.34, +0.65] | -0.83 |
| b_skip16+T1 | +0.67 [+0.29, +1.10] | -0.06 [-0.24, +0.13] | +0.01 | +0.87 [-1.12, +2.81] | -0.72 [-1.76, +0.24] | -0.15 |
| c_b_skip16 | +0.86 [+0.49, +1.25] | +0.13 [-0.16, +0.41] | -0.00 | -0.51 [-2.06, +1.04] | -2.10 [-4.10, -0.09] | -1.30 |
| **c_b_skip16+T1** | +1.03 [+0.64, +1.42] | +0.29 [-0.01, +0.59] | +0.37 [+0.07, +0.68] | +1.28 [-0.68, +3.24] | -0.31 [-1.71, +1.05] | +0.87 |

PB avg F1 under diagnostic gates, test, delta vs T1 (T1 = 56.96 oracle / 29.20 true-pi):
| arm | oracle F1 | true-pi F1 |
|---|---|---|
| a_pos+T1 | +0.15 [-1.17, +1.47] | **+1.62 [+0.50, +2.86]** |
| a_pos_despike+T1 | +0.35 [-0.65, +1.36] | +0.70 [-0.13, +1.63] |
| b_skip16+T1 | -0.66 [-1.58, +0.17] | -0.29 [-1.09, +0.45] |
| c_b_skip16+T1 | -0.16 [-1.49, +1.15] | +1.06 [-0.14, +2.30] |

On dev the true-pi F1 for a_pos+T1 is -0.38 [-1.43, +0.66] vs T1, so the test gain did not show up on dev. Treat it as unconfirmed.

## Reading
- Stacking: the token fixes stack with T1 on PRMBench (+0.24 to +0.29 test, CIs at or just above 0; dev-table +0.26 excludes 0). On PB SLA, T1 already captures the gain, and no token arm beats T1 on both dev and test with a CI excluding 0.
- None of the token arms works without T1: a_pos alone loses to T1 on PB SLA. The step-position centering is still needed on top of the token null.
- realized_z: the token null helps both benchmarks by about the same amount (+.057 PB, +.053 PRMB). Its PB within-AUC goes down (.593 -> .569), the same position-credit effect seen with T1. It is "stabler" in the sense that the sign flip is gone and the gain is consistent, but the cross-benchmark gap stays: PB errors after step 5 are not more surprising than the model expected.
- realized_drv: the EMA warm-up gives a real single-feature gain, mainly in within-AUC (PRMB .780 -> .799, PB .660 -> .669). In fusion it is redundant with chosen_surprisal (base R0 correlation .89 on PB correct steps, from agent_feature_fix/REPORT.md; not recomputed for b), so it does not add score.
- Search budget: 11 variants x 2 (alone/+T1) on dev, and 4 frozen candidates x 2 on test (plus the dev-table rerun).

## Files
`tok_extract.py` (raw pkl -> token npz, parity gate), `tl_lib.py` (token-level rz / rd / cs builders and pool tables), `tl_common.py`, `tl_eval.py` (`screen` / `final`), `signflip.py`;
outputs `SCREEN_DEV_{processbench,prmbench}.json`, `FROZEN.json`, `FINAL_EVAL.json`, `SIGNFLIP_TEST.json`, `*.log`.
To rerun: restore the two raw pkls, run `tok_extract.py` for each bench (about 1 h each on the PC, mostly unpickling and per-row calibration), then `python tl_eval.py final` (3 min).

# VPPO first-error swap, Stage 0 + Stage A (2026-12-05)

Approved by Omri 2026-12-05 07:15 UTC ("מאושר") for Stage 0 and Stage A only. Stage B (RL) is NOT approved.
Design: /mnt/project-files/rl_survey_2026-12/RL_SURVEY_AND_EXPERIMENT_DRAFT.md (v2), section 2.3.
Target paper: VPPO "Save the Good Prefix", arXiv 2601.18984.

## Question
Does SynCal-corrected-simple-v1's first-error rule (frozen Qwen2.5-Math-7B-Instruct telemetry, recalibrated on the
rollouts themselves) give VPPO a rewarded prefix that is as safe and as long as VPPO's PRM rule
(Qwen2.5-Math-PRM-7B, first step with score < 0.8)?

## Arms (2 only)
| Arm | First error on a wrong rollout |
|---|---|
| A (paper) | first step with Qwen2.5-Math-PRM-7B score < 0.8 (`prm_score.py`) |
| B (ours) | SynCal-simple first-error rule: first step with G > tau, G/tau refit and recalibrated on these rollouts |

## Pipeline
| # | Where | Script | Output |
|---|---|---|---|
| 0 | PC, CPU | general SynCal stage 3-5 driver (in the SynCal worktree; acceptance: PARAMS bitwise + TAU 1e-12 on PB/PRMB dev) | driver + check log |
| 1 | AIRCC login | `prepare_prompts.py --n 300 --seed 0` | inputs/prompts.jsonl |
| 2 | AIRCC GPU | `gen_rollouts.py` (Qwen3-4B-Base, G=8, temp 1.0, 4096 tokens, VPPO prompt) | rollouts/ |
| 3 | AIRCC GPU | `prm_score.py` (arm A) | prm/PRM_SCORES.json |
| 4 | AIRCC GPU | telemetry C + V3/V4 variants of rollouts with the ssl_one_experiment_v1 pipeline (Qwen2.5-Math-7B-Instruct) | steps/STEPS_vppo_{C,V3,V4}.npz |
| 5 | AIRCC GPU | `mc_reference.py` (M=8, binary search, evaluator side) | mc/MC_REFERENCE.json |
| 6 | PC, CPU | Stage 0 driver on STEPS_vppo_* -> first-error rule (arm B) | SYNCAL_FIRST_ERROR.json |
| 7 | PC, CPU | `metrics.py` | METRICS.json |
| 8 | AIRCC | raw data -> Drive `cluster_results/vppo_first_error_v1/` + md5 check (AIRCC rule 2026-11-30) | MANIFEST |

## Rules
- Label isolation: scorers (steps 3, 4, 6) never read `rollouts/evaluator_only/`. Only `mc_reference.py` and
  `metrics.py` read gold/labels.
- Frozen SynCal recipe is not changed. The dev TAU values are not reused: the calibration runs on the rollouts.
- Pre-declared go rule for Stage B (not approved yet): B.M2 >= A.M2 - 5 points AND B.M3 >= 0.8 x A.M3.
- Backend (Omri 2026-12-05): HF transformers generate (`hf_gen.py`), no vLLM on AIRCC. Acceptance of the Stage 0 driver with tolerance (L-SML weights and SynCal tau to 1e-12, other arrays bitwise, identical flags) approved by Omri 2026-12-05.
- Known deviations from the paper: rollouts use the plain-text form of VPPO's system prompt on a base model with
  "Step 1:" prefilled; generation is cut after the first complete \boxed{}; grader = math_verify if installed,
  else normalized string match (recorded in ROLLOUT_REPORT.json).

# VPPO first-error, Stage A: provenance (2026-12-06)

Code: branch claude/vppo-first-error-2026-12-05, commit 0c736ade4 (results/vppo_first_error_v1/); SynCal driver
run_any.py on claude/syncal-any-driver-2026-12-05 (7e0ac6230). Cluster: AIRCC cycle4, B200, nvcr pytorch:25.01.

## Data
- Prompts: 300 questions sampled (seed 0) from axon-rl/MATH-lvl3to5-8k train (columns: answer, problem; NO solution
  column, so there is no reference solution; inputs/evaluator_only/ has none).
- Rollouts: policy Qwen/Qwen3-4B-Base, HF transformers generate, T=1.0, top_p=1.0, max_new 4096, seed 0, G=8,
  VPPO base prompt (vppo_common.BASE_TEMPLATE, ending "Solution:\nStep 1:"), 8 prompt shards merged in prompt order.
  2400 rollouts, 2099 parsed, 301 unparsed, 70 without a boxed answer, 2 hit max_new; accuracy 0.339 (math_verify).
- Verifier labels for every rollout: rollouts/evaluator_only/labels.json (evaluator only).

## Step parser (vppo_common.split_steps)
- Body = "Step 1:" (prefilled in the prompt) + generated text, after truncate_after_box (text after the line holding
  the final \boxed{...} is cut). Steps are cut at literal "Step k:" markers, each step keeps its marker and is stripped.
- A rollout is unparsed (steps = null, excluded from answers.json) when it has fewer than 2 markers, markers not
  numbered 1..K, or an empty step. Text before Step 1 cannot exist (Step 1 is prefilled). Count: 301 of 2400.

## Telemetry (stage-1 raw files kept: telemetry*/runs/processbench_<V>/external_telemetry.pkl, with gen_token_ids,
token_entropies, token_spilled_energies, token_logsumexp, top-50 logprobs, step_token_spans)
- Separate teacher-forced pass over the given text (not the T=1 sampling distribution of generation).
- Arm external (telemetry/): Qwen/Qwen2.5-Math-7B-Instruct rev ef9926d75ab1d54532f6a30dd5e760355eb9aa4d, prompt style
  qwen_cot_chat, chain = steps joined by "\n\n". q1765_r5 (and its V3/V4) dropped: longer than the 4096-token context
  (inputs/CTX_DROP.json, Omri 2026-12-05). C 2098, V3 2092, V4 2039 rows. V4 smoke prefix check report-only
  (PREFIX_TOL=inf; measured max channel diff 0.129, ids/spans equal). extract GATE PASS (7.6e-7) for C/V3/V4.
- Arm B-self (telemetry_self/): Qwen/Qwen3-4B-Base rev 906bfd4b4dc7f14ee4320094d8b41684abff8539, prompt = VPPO base
  prompt, chain = the generated text itself (original whitespace; 2098/2098 equal to the response), via
  telemetry/vppo_self_driver.py. extract GATE FAIL by 1.9e-6 > 1e-6 (all three variants): NOT used pending Omri.
- V3/V4 sidecars: inputs/SIDECAR_vppo_V3/V4.jsonl: uid, parent_uid (base rollout), k (1-based step), variant type,
  V4 donor_uid + donor_step.

## References
- PRM arm A: Qwen/Qwen2.5-Math-PRM-7B, first step with reward < 0.8 (prm/PRM_SCORES.json).
- MC: mc/MC_REFERENCE.json (757 ok of 1380 verifier-wrong parsed rollouts).
- Judge: judge_v1/ (packet v2 adapted from Step 463: gold answer only, local validity, step_reasons). Main judge
  claude-opus-main (Opus step-judge agents) on 1584 items; second judge claude-opus-second (independent Opus, separate
  packet) on a random 10% (158). Item map in judge_v1/private/ITEM_MAP.json. Seeds in private/PACKET_REPORT.json.

# Pre-registration: prefix-resampling "lock" view, ProcessBench dev (DRAFT, awaits Omri approval)

Written 2026-12-19, BEFORE any generation. Commit of the final version of this file = the frozen rule.
No change after continuations or labels are seen. Test half (SPLIT.json) is not touched.

## Inputs
- Answers: ProcessBench dev half (SPLIT.json): 1,695 answers (1,095 wrong, 600 clean). Fields used for generation:
  problem, steps. No step label and no final_answer_correct field goes into the generation input file.
- Reader: Qwen2.5-Math-7B-Instruct (same model and same solve prompt as telemetry: data_loaders.math_prompt,
  steps joined with "\n\n", chat template, assistant turn left open after the prefix).
- Step score: frozen SynCal-corrected-simple-v1 G (export_syncal_g.py, hash check vs FROZEN_SIMPLE.json must pass).
  Context scorer: TELE_N16 (score__TELE_N16).

## Generation (label-free)
- For each answer with m steps and each t = 0..m-1: prefix P_t = question + steps 1..t (P_0 = question only).
- K = 8 continuations per prefix (v2), only for P_{c-1} and P_c of the 3 candidates; save per-token logprob. temperature 0.7, top_p 0.95, seed 20261219 + hash(uid, t),
  max_new_tokens = min(2048, 4096 - prompt_len). vLLM with prefix caching.
- a_orig = last \boxed{} in the original answer (data_loaders._extract_boxed). a_hat = last \boxed{} of a continuation.
  Equality = math-equivalence grader of the repo (same as answer-level MATH cells). No boxed = "no answer" (not equal).
- q(t) = share of the K continuations from P_t with a_hat == a_orig. q(m) := 1 (the full answer states a_orig).

## Derived step quantity (label-free)
- Lock jump of step j (1-based, j = 1..m): J(j) = q(j) - q(j-1). High J = after step j the reader commits to the
  original final answer; before step j it did not.

## Readouts (v2, 2026-12-19 19:10: SML primary; v1 R1 kept as context)
- R1-SML (PRIMARY, v3 2026-12-19 19:40): candidates = all steps with G > TAU (frozen synthetic-calibrated TAU 1.5396525250429214);
  if no step passes, the single argmax-G step. Views per candidate c: G(c) (old telemetry, surprise at the step);
  V1 J(c) (lock to a_orig, MC value change); V2 drop of entropy of the K final answers (answer-level information gain);
  V3 change of mean token logprob of the continuations (DeepConf / self-certainty on own continuation).
  Length view dropped (no theory). L-SML (project code, R0 settings) over all candidate items of PB dev (no labels).
  Flag the candidate with the highest SML score. Generation only for P_{c-1}, P_c, K = 8.
  Stage-1 recall (share of wrong answers with origin in the candidate set) is reported, not used for any choice.
- R0 (baseline): argmax G (ties -> earliest). Reference values: hit@1 .352, before-origin .15.
- R1 (context, telemetry + veto): candidates = the 3 steps with the highest G (all steps if m < 3), in G order.
  Flag the first candidate with J > 0. If no candidate has J > 0, flag argmax G.
- R2 (context): dense-only arm dropped in v2 (no dense generation).
- R1-TELE (context): R1 with TELE_N16 in place of G.
- R3 (context, outcome-anchored, needs gold final answer joined from source datasets): R1 with
  D(j) = p(j-1) - p(j) > 0 in place of J > 0, p(t) = share of continuations equal to the gold answer.

## Metrics
- hit@1 = mean over dev wrong answers of 1[flag == first-error step].
- before-origin rate = share of dev wrong answers with flag < first-error step.
- Paired difference R1 - R0: question-group bootstrap, 2,000 draws, seed 20261219, 95% percentile CI.

## Go rule (all three on R1-SML with SynCal G, PB dev wrong answers)
1. hit@1(R1-SML) >= 0.42.
2. CI lower bound of [hit@1(R1-SML) - hit@1(R0)] > 0.
3. before-origin rate(R1-SML) <= 0.10.
- NO-GO: report, stop. No K=8, no other candidate count, no test run, unless Omri asks.

## Reported without decision
- Share of wrong answers where all J(j) <= 0 on the 3 candidates (fallback rate), by subset.
- q(0) distribution (the reader alone reproduces a_orig), by subset; truncation rate; no-boxed rate.
- Clean answers: max_j J(j), and answer-level AUC (clean vs wrong) of max J and of q(0).
- R2, R1-TELE, R3, same rules on PRM-7B / PRM-72B scores.

## Pre-run sanity (smoke, 20 answers; stop if failed)
- a_orig extracted for >= 95% of answers; boxed present in >= 90% of continuations; truncation <= 5%.

## Amendment A1 (2026-12-19, approved by Omri in thread 18:19 UTC, BEFORE any generation; no continuation or label seen)
- Stage 0 found a_orig (last \boxed{} of the original answer) for 1,506 / 1,695 dev answers (88.8%).
- For the 189 answers without \boxed{}: a_orig := reader completion. Input = chat-template prompt (math_prompt) + all m steps
  joined with "\n\n" + "\n\nTherefore, the final answer is $\boxed{"; greedy decoding, max 40 new tokens; a_orig = content up to
  the balancing "}". Same reader model, no labels. a_orig_source ("boxed" / "reader") is saved per answer and reported.
- The smoke criterion "a_orig >= 95%" applies after this step.

## Amendment A2 (2026-12-19, BEFORE any generation; reported to Omri)
- The Inputs line says the reader uses "the same solve prompt as telemetry: data_loaders.math_prompt". The G cell
  (STEPS_processbench_C, ssl_one_experiment_v1 job processbench_C) was in fact scored with
  run_prmbench_prm_telemetry.py --mode instruct --prompt-style qwen_cot_chat: system = "Please reason step by step, and
  put your final answer within \boxed{}.", user = problem. "Same as telemetry" is kept; the generation uses that prompt
  (checked: prompt ids identical to standalone_prompt_ids; prefix token ids identical to the telemetry chain tokens up to
  each step end). math_prompt is not used.

## Amendment A3 (2026-12-20, BEFORE any generation; "N5" relayed by the coordinator as approved by Omri 2026-12-19 18:19 UTC)
- P_0 (question only) is sampled for every dev answer, not only where a candidate is step 1, so that q(0) (reported
  above) is defined for all answers. Distinct prefixes 5,783 -> 7,101. No readout rule changes.

## Amendment A4 (2026-12-20, approved by Omri in thread 15:44 UTC "מאשר a4"; BEFORE the full run, no label seen)
- Smoke (20 answers) under T=0.7/top_p=0.95 gave 18.5% continuations that collapse into uniform-distribution garbage and
  hit max_new_tokens (vLLM FlashInfer, FLASH_ATTN, FlashInfer-no-TRT and HF transformers/sdpa all ~18%; q agrees with HF
  within 0.03-0.045). Cause = the reader on some prefixes (top-1 logprob ~ -7 already at the first generated token), not the pipeline.
- Sampling changed to T=0.7, top_p=0.95, **min_p=0.1** (smoke: boxed 95.7%, truncation 5.5%). Everything else unchanged.
- "No boxed = not equal to a_orig" kept. Sanity truncation limit raised 5% -> 10% (documented reason above).
- Reported in addition: collapse (truncation) rate by subset, and q recomputed with truncated continuations dropped from the denominator (sensitivity).
- Backend: vLLM 0.34 (ws_c4/venvs/verl_vllm_20261205), default attention backend (FlashInfer), prefix caching on.

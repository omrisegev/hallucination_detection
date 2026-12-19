# ReTraceQA telemetry run on AIRCC: plan (2026-12-19)

Status: PLAN ONLY. Nothing is submitted. Omri must approve in writing in the thread "Plan ReTraceQA telemetry run on AIRCC".

Request (Omri, 2026-12-19): run all small models that ReTraceQA compares on AIRCC, extract telemetry, save it to our
Google Drive. Also build and save the synthetic errors for each model.

## 1. The data (checked 2026-12-19)

| Item | Value |
|---|---|
| Paper | ReTraceQA, arXiv 2510.09351, ACL 2026 main |
| Source | HF `sapienzanlp/ReTraceQA`, commit `ef4e4174092e5b4cd905580381175a7801d6f25d` (not gated). Copy: `hf_ef4e4174/` + `SHA256SUMS.txt` |
| Code | GitHub `SapienzaNLP/ReTraceQA` @ `4183556b` |
| License | CC BY-NC-SA 4.0 (research use OK; do not redistribute outside the project) |
| Size | 2,421 traces, 4 subsets: CSQA 899, OBQA 428, QASC 464, StrategyQA 630 |
| Split | None. Each HF subset has one split `train`. One trace per question (0 duplicate questions) |
| Fields | question, choices (MCQ; null for StrategyQA), answer, model_output (`<paragraph_i>` steps), model_name, annotation (first-error index, -1 = no error), error_class, dataset_index |
| Steps | 4 to 10 per trace, mean 7.75; chars per trace p95 1,655 (about 400 tokens) |
| Labels | 1,037 traces with no error (42.8%); first error at step 0: 16 only. 42% of traces start with a short header step ("Reasoning process:") |
| Error classes | hallucination 693, reasoning 453, misinterpretation 236 |
| Protocol | ProcessBench first-error F1 (accuracy on error traces, accuracy on clean traces, harmonic mean) |

Traces per generator (one generator per trace):

| Generator | CSQA | OBQA | QASC | SQA | Total | Error rate |
|---|---|---|---|---|---|---|
| Llama-3.2-1B-Instruct | 193 | 138 | 104 | 159 | 594 | .709 |
| Llama-3.2-3B-Instruct | 176 | 71 | 93 | 101 | 441 | .515 |
| Phi-4-mini-instruct | 160 | 46 | 87 | 124 | 417 | .525 |
| Qwen2.5-1.5B-Instruct | 136 | 78 | 84 | 42 | 340 | .635 |
| Llama-3.1-8B-Instruct | 101 | 45 | 80 | 59 | 285 | .449 |
| Qwen2.5-3B-Instruct | 93 | 31 | 7 | 86 | 217 | .512 |
| Qwen2.5-7B-Instruct | 40 | 19 | 9 | 59 | 127 | .488 |

Consequences:
- Self-only reading gives 127 to 594 traces per reader. This is too small to fit L-SML and calibrate TAU per reader.
- Generation context (ReTraceQA `config/inference/*_test.yaml` + `prm_benchmark.yaml`): zero-shot, model chat template,
  system = "You are an expert in commonsense question answering. ..." (MCQ and yes/no versions), user =
  `Question:\n...\n\nChoices:\nA. ...`, temperature .7, top_p .95, max_tokens 2048, generation_index 0.
- The original `\n` vs `\n\n` separators are lost (the paper split on both). We join steps with `\n\n` (as our driver does).

## 2. Decisions (recommended default in bold)

| # | Decision | Options | Recommended | Why |
|---|---|---|---|---|
| D1 | Readers | (a) each of 8 readers reads all 2,421 traces; (b) each generator reads only its own traces; (c) 7 small models only, all traces | **(a): 7 generators + Qwen2.5-Math-7B-Instruct (frozen SynCal reader)** | Gives the 7x7 self/cross matrix; Math-7B links to the frozen recipe for the confirmation test (P7). Cost of (a) is about the cost of (b), because model load dominates |
| D2 | Reader prompt | frozen `qwen_cot_chat` (math system prompt) vs ReTraceQA generation prompt | **ReTraceQA prompt for all 8 readers** (new style `chat_system`; frozen styles unchanged) | Self-reading then equals the generation context. Math-7B with ReTraceQA prompt is a deviation from the frozen telemetry; record it |
| D3 | Feature set | TELE16 bank + STEPS tables (stats [S,11,4], step5 [S,5], digit_active [S,3], offsets), `extract_steps.py` GATE PASS | **Same as frozen pipeline, no new feature** | Required by SynCal-simple-v1 stage 1 |
| D4 | Synthetic variants | V3 (last number +-1), V4 (step from another answer to the same question), others (V5-V10) | **V3 + V4 only** (the two that SynCal calibration uses) | V3 is weak here: only 345 traces (14.3%) have an editable number in steps 2..n (CSQA 2%, SQA 40%). V4 carries the calibration |
| D5 | V4 donors | ReTraceQA has one trace per question, so V4 has no donor | **Generate donors: each trace's own generator, same prompt and sampling as the paper, n=6 per question, keep traces that pass the paper filter (4-10 steps)** | V4 needs same-question donors. Donors are inputs only; they are not scored as parents |
| D6 | Parents for V3/V4 | dev half only (SSL convention) vs all 2,421 | **All 2,421** | Building variants reads no label; the calibration runs on the dataset's own answers |
| D7 | Split | none vs dev/test | **Question-level 50/50 split, stratified by subset x generator (no label), seed 20261219. Test labels sealed** | ReTraceQA is the clean confirmation set (P7). The run itself reads no label |
| D8 | Drive upload path | rclone on PC (C: ~15 GB free) vs rclone on cycle4 | **PC, one reader at a time: pull, rclone copy, rclone check md5, then delete the local stage copy** | Raw size is about 1.5-2.5 GB per reader (estimate from the Socratic run). Delete only the staged copy, only after md5 OK |

## 3. What runs (after written approval)

| Step | Where | What | Output |
|---|---|---|---|
| S0 | cloud / PC, CPU | `prepare_retraceqa.py`: parquet (sha checked) -> driver answers JSON per row (question = ReTraceQA query, system prompt, steps, group = subset:dataset_index, generator, uid = hash); SPLIT.json; labels in a separate sealed file | `inputs/` |
| S1 | AIRCC, 7 GPU jobs (small) | `gen_donors.py`: HF generate (transformers 4.57.6, bf16), each generator on its own questions, n=6, seed fixed; paper parse + filter | `donors/` |
| S2 | CPU | `make_variants_v34.py` logic (V3, V4) with group = question, donors from S1; one sidecar per parent | `variants/` (V3 ~345, V4 ~2,400 rows) |
| S3 | AIRCC, 8 GPU jobs (1 per reader, CR + V3 + V4) | `run_prmbench_prm_telemetry.py --mode instruct --prompt-style chat_system`; 12-row preflight + smoke per reader; G7 seq-vs-batch check per new model | `runs/<reader>_<CR|V3|V4>/` raw pkl |
| S4 | AIRCC CPU | bank builders + `extract_steps.py` (GATE PASS required per cell) | `steps/`, `banks/` |
| S5 | PC | pull raw + steps + logs + manifests, rclone copy to Drive, rclone check (md5) | Drive `gdrive:hallucination_detection/cluster_results/retraceqa_telemetry_v1/` + MANIFEST.md |

Not in this run: analysis, SynCal stages 3-5, PRM baselines, realism checks. They come later, with their own approval.

Branch: `claude/retraceqa-telemetry-2026-12-19`, cut from the commit that the Socratic external run (2026-12-06) used.
Push of the experiment branch is covered by the standing OK. No merge.

## 4. Readers and access

| Reader | HF id | Access on AIRCC | Notes |
|---|---|---|---|
| Qwen2.5-1.5B/3B/7B-Instruct | `Qwen/Qwen2.5-*-Instruct` | public | pin revision at download |
| Llama-3.2-1B/3B-Instruct, Llama-3.1-8B-Instruct | `meta-llama/*` | **gated**: needs Omri's HF token with the Meta license accepted | 8B was cached on an older cycle; check cycle4 cache first |
| Phi-4-mini-instruct | `microsoft/Phi-4-mini-instruct` | public (MIT) | native in transformers 4.57.6 |
| Qwen2.5-Math-7B-Instruct | already cached, rev `ef9926d7` | OK | frozen reader |

Compute nodes are offline: download all snapshots on the login node into `$S/hf_cache` before sbatch.

## 5. Risks and checks

| Risk | Check / mitigation |
|---|---|
| Llama-3 and Phi-4 tokenizers group digits (up to 3 per token); digit channels assume single digits | CPU check of `digit_token_ids.py` per tokenizer before S3; if it fails, stop and report (no silent change) |
| bf16 seq-vs-batch logprob drift on new models (G7 failed for Qwen3-8B before) | G7 per reader in smoke; documented exception only with Omri's OK |
| Math-7B reader is out of domain on commonsense | Record; the 7 generator readers are the in-domain contrast |
| V3 coverage low (14%), concentrated in StrategyQA | Report coverage per subset; no new variant without Omri |
| V4 donor step can be a correct alternative | Known caveat (DIAG_REALISM 4.B); report |
| PC disk (C: ~15 GB) | Per-reader staging (D8) |
| Spot preemption | Driver checkpoints; resume |

## 6. Budget

| Part | Estimate |
|---|---|
| S1 donors: 2,421 questions x 6 samples, ~350 tokens each, HF generate, 7 models | 2-4 GPU-h |
| S3 telemetry: 8 readers x ~5,200 rows (CR 2,421 + V3 ~345 + V4 ~2,400), ~550 tokens per row, forward only | 3-5 GPU-h (model load and preflight dominate) |
| Smoke, G7, retries | 2-3 GPU-h |
| **Total** | **~8-12 GPU-h; requested cap 20 GPU-h** (cycle4 has ~2,100 GPU-h) |

Reference: the external Hard2Verify + Socratic collection (6,190 records, 53,970 steps) used 0.38 GPU-h of compute.

## 7. Rules that apply

- Label-free: no label enters S0-S4 (labels go to a sealed file at S0).
- AIRCC: `/preflight` before sbatch; raw data to Drive + md5 check before the run counts as done.
- Never stop processes without asking. Delete nothing before backup is verified and Omri agrees.
- The RC session on the PC sees only approvals written in the thread.

## 8. Use of the reader-writer framing (added 2026-12-19, after Omri accepted it)

Source: `/mnt/project-files/feature_families_theory_2026-12-19/FEATURE_FAMILIES_THEORY_HE.md`, prediction N2.
This run gives the writer x reader matrix (7 writers x 8 readers) at no extra GPU cost.

Changes to the plan:

| # | Change | Why |
|---|---|---|
| T1 | D1 (8 readers, all traces) is now required, not only recommended | N2 needs all off-diagonal cells |
| T2 | D2 (ReTraceQA generation prompt for every reader) is required | A different prompt adds KL(w‖q) on the diagonal and hides the self-reading effect |
| T3 | Keep `generator`, `subset`, and `reader` in every row and in the STEPS tables | Cell key = (writer, reader) |
| T4 | Keep `--logprob-top-k 50` (driver default; ids + logprobs) and the per-token entropy | N1 needs H_t and the rank of x_t from the stored top-k |
| T5 | Record the generation sampling (T .7, top_p .95) in the manifest | Claim 1 holds at T=1. At T=.7 the expected excess on the diagonal is below 0 |
| T6 | Pre-register N2 before any label is read (analysis thread, CPU, after this run) | The framing was built post hoc; N2 must be a clean test |

N2 pre-registration draft (to freeze before analysis; dev half only, test sealed):
- Per cell (writer, reader): family excess over a null for surprise (S) and level (L) on labeled error steps vs clean steps; ratio S/L.
- Writer-reader distance, label-free: mean step excess surprise e of that reader on all text of that writer. Secondary order: self < same family (Qwen 1.5/3/7, Llama 1B/3B/8B) < other family < Math-7B.
- Prediction: S/L is lowest on the diagonal and rises with distance (Spearman over the 49 generator-reader cells > 0; diagonal below off-diagonal median).
- Power risk: writer Qwen2.5-7B has 127 traces (~62 with an error) and QASC has 7 for Qwen2.5-3B. Report CIs per cell; pool by family if a cell has < 50 error traces.
- Known counter-evidence: cross-model conditional correlation at answer level was higher than within-model (11-14), and Goel et al. 2025.
- Side prediction from section 3.4: commonsense text has few numbers (V3 14%), so the digit family should add almost nothing here.

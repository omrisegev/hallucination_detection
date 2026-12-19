# ReTraceQA telemetry run: runbook for the RC session on Omri's PC (2026-12-19)

Approval: Omri wrote "מאשר" on 2026-12-19 18:19 UTC in the thread "Plan ReTraceQA telemetry run on AIRCC" for PLAN.md
(sections 1-8), including D8 (delete the PC stage copy of a reader only after its rclone check passes).
Budget cap: 20 GPU-h. Stop and report if the measured rate projects above the cap.
Rules: CLAUDE.md AIRCC rules, `/preflight` PASS before any sbatch, never stop processes you did not start, label-free
(LABELS_SEALED.json is never read by any step here), every run ends with raw data on Drive + rclone check (md5).

## 0. Code
- Worktree of `claude/retraceqa-telemetry-2026-12-19` (never switch branches in the main checkout). Record the commit.
- Copy the checkout to AIRCC as a frozen dir `$S/code_retraceqa_v1` (S = the cycle4 workspace used by the Socratic run
  on 2026-12-06). Record `git log -1 --format=%H` in `$R/retraceqa_telemetry_v1/CODE_COMMIT.txt`.

## 1. Inputs (login node, CPU)
- Download the 4 parquet files of HF `sapienzanlp/ReTraceQA` at revision `ef4e4174092e5b4cd905580381175a7801d6f25d`
  (paths `<subset>/train-00000-of-00001.parquet`) to `$R/retraceqa_telemetry_v1/hf/`.
- `python results/retraceqa_telemetry_v1/prepare_retraceqa.py --hf-dir .../hf --out $R/retraceqa_telemetry_v1/inputs`
  (it checks sha256). Expected: n 2421, dev 1218 / test 1203, 1 tag repair, 2 missing annotations.

## 2. Models (login node)
Snapshot to `$S/hf_cache` (exactly one snapshot each), record revisions in `MODELS.json`:
Qwen/Qwen2.5-1.5B-Instruct, Qwen/Qwen2.5-3B-Instruct, Qwen/Qwen2.5-7B-Instruct, meta-llama/Llama-3.2-1B-Instruct,
meta-llama/Llama-3.2-3B-Instruct, meta-llama/Llama-3.1-8B-Instruct, microsoft/Phi-4-mini-instruct;
Qwen/Qwen2.5-Math-7B-Instruct is already cached (rev ef9926d7).
The 3 Llama repos are gated. Use an HF token that already exists on the PC or AIRCC. If none works, do every other
step, then stop and report "need HF token with Meta license" (do not ask for the token in a file in git).

## 3. CPU gates (all 8 readers), before any GPU job
- G-prompt: `--prompt-style chat_system` prompt ids build for every reader (Phi-4-mini template has no BOS: accepted).
- G-align: `build_chain` + `step_token_spans` + `assert_alignment(strict=False)` on all 2,421 rows per tokenizer;
  report mismatch / whitespace counts (same diagnostics as the driver).
- G-digit: run the bank's `digit_token_ids.py` per tokenizer. Llama-3 and Phi-4 tokenize up to 3 digits per token.
  If the digit channels are undefined or fail for a tokenizer, STOP and report (no silent change of the bank).

## 4. S1 donors (7 GPU jobs)
- Smoke: `gen_donors.py --limit 4` with Qwen2.5-1.5B (one job, <15 min). Check parse/filter pass rate.
- Full: one job per generator, `--gpus=1 --requeue`, offline env as in the ssl_one_experiment job (wheelhouse install,
  HF_HUB_OFFLINE=1). `--model` = the snapshot dir. Exit 85 = preempted before done: resubmit (chain linearly).
- Report per generator: questions, passed samples, questions with >= 1 donor.

## 5. S2 variants (login node, CPU)
`python results/retraceqa_telemetry_v1/make_variants_rtq.py --answers inputs/answers.json --donors-dir donors/ --out inputs/`
Expected V3 345 rows; V4 about 2,300-2,400 rows.

## 6. S3+S4 telemetry (8 GPU jobs, one per reader: CR, V3, V4 in sequence)
- Template: the Socratic external job of 2026-12-06 (CR/V3/V4, jobs 427203-5; PB-type answers.json path: graft zero
  rewards, external bank builder v2, `extract_steps.py` GATE PASS). Change only: inputs, `--model <reader snapshot>`,
  `--prompt-style chat_system`, the reader's tokenizer for the bank, output dirs `$R/retraceqa_telemetry_v1/{runs,banks,steps}/<reader>_<CR|V3|V4>/`.
- Keep `--logprob-top-k 50` and `--max-batch 1`.
- Preflight per reader: 12 rows of CR (and the preC rows for V3/V4) + the smoke check. The smoke comparison with stored
  readouts does not exist for ReTraceQA: replace it by schema + finite-value + prefix-equality checks (parent vs child
  prefix before step k must give equal per-token values; tolerance as in the Socratic run). Record what was checked.
- Every cell must print GATE PASS. A reader whose cell fails: stop that reader and report, continue the others.

## 7. S5 Drive (per reader, from the PC)
- Pull the reader's runs/banks/steps/jobs + manifests to a PC stage dir, `rclone copy` to
  `gdrive:hallucination_detection/cluster_results/retraceqa_telemetry_v1/`, `rclone check` (md5) = 0 differences, then
  delete only that stage copy (Omri OK, D8). Also upload inputs/ (incl. LABELS_SEALED.json), donors/, MODELS.json,
  CODE_COMMIT.txt, VARIANTS_RTQ_REPORT.json. Write MANIFEST.md (file count, sizes, md5 list).

## 8. Report to the thread
Job ids, GPU-h used, gates per cell, row counts per reader x condition, Drive path, file count, rclone check result.

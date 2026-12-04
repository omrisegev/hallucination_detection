# Running SynCal-corrected-simple-v1 on the other machine (2026-12-05)

Omri's request (2026-12-05): put on Google Drive everything the other machine needs to run the frozen primary candidate
`SynCal-corrected-simple-v1`, and to submit AIRCC jobs that use it. The intended use is inside an RL post-training
loop.

Omri's rule: **the synthetic calibration is part of the algorithm.** It runs again before every new dataset or
benchmark, and for every new model. The frozen TAU values in `simple.py` belong to the two dev benchmarks
(ProcessBench, PRMBench) with Qwen2.5-Math-7B-Instruct telemetry. Do not reuse them on other data.

## 1. Where everything is

Drive folder: `gdrive:hallucination_detection/syncal_simple_handoff_2026-12-05/` (My Drive > hallucination_detection >
syncal_simple_handoff_2026-12-05). It keeps repository paths.

| part | where | what |
|---|---|---|
| git history | `results/syncal_simple_handoff_2026-12-05/git/syncal_simple_line.bundle` on Drive | branch `claude/ssl-step-threshold-2026-11-19` at tag `syncal-simple-handoff-v1`, every tag on it, and the two pipeline branches `claude/ssl-one-experiment-2026-11-18` and `claude/realized-z-stability-2026-11-28` (also on GitHub). Base: the GitHub branch `claude/raw-null-gate-2026-10-30` (`f446884e`). |
| data outside git | the 2026-12-03 Drive folder `gdrive:hallucination_detection/syncal_handoff_2026-12-03/` | the 360 files of `results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt`. They cover every file the frozen recipe, its parameter fit and its calibration open (42 files, checked 2026-12-05: 21 in git, 21 only on Drive; 360 of 360 Drive hashes match). |
| uncommitted docs | `results/syncal_simple_handoff_2026-12-05/working_tree_docs/` on Drive | the Mac's working copies of HISTORY, PROGRESS, LESSONS and Research_Directions, and their diff against the commit (other sessions' text, never committed) |
| AIRCC pipeline | on AIRCC, `/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4/` | the code checkouts, bank builders, wheelhouse and the experiment's outputs (section 4). **Not yet on Drive**: this Mac has no `aircc` ssh entry. Section 4 gives the upload command to run from a machine that reaches AIRCC. |

## 2. Restore and check (once)

From your repository, in a new worktree:

```
git fetch origin claude/raw-null-gate-2026-10-30
git cat-file -t f446884e9ffe644acc4cccb7afc14c6463614a2d          # must print: commit
rclone copy gdrive:hallucination_detection/syncal_simple_handoff_2026-12-05/results/syncal_simple_handoff_2026-12-05/git <DOWNLOAD_DIR>
git bundle verify <DOWNLOAD_DIR>/syncal_simple_line.bundle
git fetch <DOWNLOAD_DIR>/syncal_simple_line.bundle "refs/heads/claude/ssl-step-threshold-2026-11-19:refs/heads/claude/ssl-step-threshold-2026-11-19" "refs/remotes/origin/claude/ssl-one-experiment-2026-11-18:refs/heads/claude/ssl-one-experiment-2026-11-18" "refs/remotes/origin/claude/realized-z-stability-2026-11-28:refs/heads/claude/realized-z-stability-2026-11-28" "refs/tags/*:refs/tags/*"
git worktree add <WORKTREE_DIR> claude/ssl-step-threshold-2026-11-19
```

Check that `git -C <WORKTREE_DIR> rev-parse HEAD` equals `git rev-parse "syncal-simple-handoff-v1^{commit}"`. If a tag
already exists with another target, do not force it; report it.

Then, from the worktree root:

```
rclone copy gdrive:hallucination_detection/syncal_handoff_2026-12-03 . --exclude MANIFEST_SHA256.txt --exclude "results/syncal_handoff_2026-12-03/git/**" --exclude "results/syncal_handoff_2026-12-03/working_tree_docs/**"
python results/syncal_handoff_2026-12-03/verify_manifest.py results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt
python -B results/syncal_simple_frozen_v1_2026-12-03/freeze.py
python -B results/syncal_cgcp_frozen_v1_2026-12-03/freeze.py
```

Expected: `360 of 360 files OK`, then `No drift` from both drift checks. Use a Python with numpy and scipy. If a check
fails, stop and report the output.

## 3. The algorithm, per new dataset and model

Read first: `CLAUDE.md` (top section), `results/syncal_simple_frozen_v1_2026-12-03/RECIPE.md`, and
`results/syncal_simple_checks_v1_2026-12-03/README.md`. The frozen recipe is one global score G and one threshold tau.
Everything below is label-free.

| stage | what | code that did it for the dev benchmarks |
|---|---|---|
| 1. Telemetry | One teacher-forced pass of the scoring model over each answer, then the feature bank, then the STEPS tables (stats [S, 11, 4], step5 [S, 5], digit_active [S, 3], offsets) | AIRCC job `results/ssl_one_experiment_v1/aircc/job.sbatch` + `common.sh` (branch `claude/ssl-one-experiment-2026-11-18`): driver `cluster/run_prmbench_prm_telemetry.py` (`--mode instruct --model Qwen/Qwen2.5-Math-7B-Instruct --prompt-style qwen_cot_chat`), bank builders (section 4), `extract_steps.py` (must print GATE PASS) |
| 2. Synthetic pairs | V3: change the last number of a step k by +-1. V4: replace step k by a step of another answer to the same question. Then stage 1 on the variants | `results/ssl_one_experiment_v1/make_variants_v34.py` (same branch); V3/V4 token tables: branch `claude/realized-z-stability-2026-11-28`, `TOK_V3V4_MANIFEST.md` |
| 3. Fit the label-free parameters on the dataset's own answers | SynCal's head-1 weights (GAP), the step-position table of the three surprise channels, the RankGauss references, the L-SML weights of G | `results/syncal_cgcp_frozen_v1_2026-12-03/build_params.py` (through Step 534's `run.py` and the replay snapshot) |
| 4. Calibrate tau on the synthetic pairs | (1-beta) quantile of pseudo-clean step scores, beta 0..1 by .01, max pseudo-metric, ties to the larger beta | `results/syncal_simple_frozen_v1_2026-12-03/calibrate.py` |
| 5. Apply | ProcessBench-type target (first error): first step with G > tau. PRMBench-type target (every wrong step): GAP and G > tau | `results/syncal_simple_frozen_v1_2026-12-03/simple.py` (`rule`, `apply`) |

**What does not exist yet:** stages 3 and 4 are written for the two dev benchmarks. `build_params.py` reads the dev
replay, and `calibrate.py` reads the dev synthetic pairs through `phase1.py`. A new dataset needs one driver that runs
stages 3-5 on any STEPS tables. Its acceptance test: run it on the ProcessBench and PRMBench dev inputs, and it must
reproduce `PARAMS_<bench>.npz` bitwise and both TAU values to 1e-12. This driver implements the frozen procedure; it
is not a new variant, and it gets no new recipe id unless its output differs.

**Decisions for Omri before the RL use:**
- Which readout the RL reward uses: the first-error rule (ProcessBench) or the every-wrong-step rule (PRMBench).
- Which model produces the telemetry. Today a fixed scorer (Qwen2.5-Math-7B-Instruct) reads the policy's answers. If
  the policy itself is the telemetry model, its distribution moves during training, and "calibrate for every new
  model" needs a schedule (for example, every N policy updates).
- V4 needs other answers to the same question. RL group rollouts provide them.

## 4. AIRCC: what lives there and how to back it up

Paths from `results/ssl_one_experiment_v1/aircc/common.sh` (2026-11-18). Account `cycle4_tau_averbuch_spot_prj`, QoS
`spot_700`, partition `power-gpu`; rediscover with `sdata` before submitting.

```
S=/shared/cycle4_tau_averbuch_spot_prj/users/omrisegev1/ws_c4 ; R=$S/results
$S/code_ssl_one_v1                  frozen checkout used by the job (HD_ROOT)
$S/code_thinkfix_bank_553de79       bank builders' cwd (scripts/prm_boost_build_bank_external_v2.py)
$R/prm_standalone_telemetry_v1/code build_bank.py, digit_token_ids.py (PRMBench bank)
$S/code_prm_boost_v1/mask_fixed, $S/code_thinkfix_rescore_v1   mask code
$S/wheelhouse/tf_thinkfix_20261010  wheels installed in the job (compute nodes are offline)
$S/hf_cache/hub/models--Qwen--Qwen2.5-Math-7B-Instruct   model snapshot (revision ef9926d7)
$R/ssl_one_experiment_v1            outputs: inputs/, steps/, banks/, runs/, jobs/
```

From a machine that reaches AIRCC, back these up to the same Drive folder with the cluster's rclone, on the cluster
(CLAUDE.md, "Results reach Google Drive via rclone ON THE CLUSTER"):

```
RC=<path of rclone on AIRCC>; D=gdrive:hallucination_detection/syncal_simple_handoff_2026-12-05/aircc
for p in code_ssl_one_v1 code_thinkfix_bank_553de79 code_prm_boost_v1/mask_fixed code_thinkfix_rescore_v1 wheelhouse/tf_thinkfix_20261010 results/prm_standalone_telemetry_v1/code; do
  $RC copy "$S/$p" "$D/$p" --exclude '__pycache__/**' --exclude '.git/**' --transfers 4 --checkers 8 --drive-chunk-size 64M
done
$RC copy "$R/ssl_one_experiment_v1" "$D/results/ssl_one_experiment_v1" --max-size 1G --exclude '__pycache__/**' --transfers 4 --checkers 8 --drive-chunk-size 64M
```

Record `git -C <dir> log -1 --format=%H` of each checkout in a note next to the upload. Do not upload the model
snapshot; it comes from Hugging Face at the revision above.

Before any sbatch: `/preflight` must pass in the same session (CLAUDE.md, AIRCC rules). A new input set gets the
12-row preflight and smoke check that `job.sbatch` already runs.

## 5. Rules

- Do not change the frozen files or the recipe. A change to G, the readout rules or the calibration rule is a new
  recipe id. The driver of section 3 must reproduce the frozen outputs first.
- Label-free: no correctness label enters stages 1-5.
- Do not push, and do not upload anywhere else, unless Omri asks.
- Every number on the dev benchmarks is development evidence, not confirmation.

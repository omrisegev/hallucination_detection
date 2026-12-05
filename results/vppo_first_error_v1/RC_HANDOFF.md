# RC handoff: VPPO first-error Stage 0 + Stage A (2026-12-05)

Who: the Claude Code session on Omri's PC (Remote Control), from the cloud thread
"Survey RL post-training and design step-score experiment". Omri approved Stage 0 + Stage A on 2026-12-05.
Read README.md in this folder first. Branch: `claude/vppo-first-error-2026-12-05` (based on
`claude/ssl-one-experiment-2026-11-18` @ 4acda6f6).

## Standing rules (CLAUDE.md + project)
- Never switch branches in C:\Users\omris\TAU\hallucination_detection. Use the existing worktree
  C:\Users\omris\TAU\wt_syncal for SynCal code; use `git fetch` + `git archive` to move this folder to AIRCC.
- `/preflight` must PASS in the same session before any sbatch. Never stop jobs you did not start. Delete nothing.
- Every AIRCC run ends with raw data -> Drive (rclone on the cluster) + md5 check.
- Push only experiment branches, with `--no-verify`. Commit code and small JSON/MD, never pkl.
- If a step fails: stop that step, report the output to the thread. Do not change rules or thresholds.
- Omri approves only in writing in the thread (RC sessions do not see card presses).

## Stage 0 (PC, CPU) — do first
In C:\Users\omris\TAU\wt_syncal (branch claude/ssl-step-threshold-2026-11-19, tag syncal-simple-handoff-v1):
1. Read RUNBOOK section 3 (Drive syncal_simple_handoff_2026-12-05/RUNBOOK.md), `results/syncal_simple_frozen_v1_2026-12-03/RECIPE.md`.
2. Write ONE driver `results/syncal_simple_frozen_v1_2026-12-03/run_any.py` (new file, frozen files untouched) that runs
   stages 3-5 on any STEPS tables: inputs = STEPS_C (real answers) + STEPS_V3 + STEPS_V4 (+ SIDECAR files);
   outputs = PARAMS npz, TAU, and per answer: first-error index (first step with G > tau, -1 if none) and the
   every-wrong-step flags.
3. Acceptance test: on PB and PRMBench dev inputs it reproduces `PARAMS_<bench>.npz` bitwise and both TAU values to 1e-12.
   Report PASS/FAIL. On FAIL stop and report the diff.
4. Commit on a new branch `claude/syncal-any-driver-2026-12-05` from the worktree HEAD (new branch, do not move the
   existing one) and push it.

## Stage A (AIRCC), after Stage 0 PASS
Work dir W=$S/results/vppo_first_error_v1 (S = current cycle4 workspace from common.sh / sdata). Model snapshots
needed on the login node first (compute nodes are offline): Qwen/Qwen3-4B-Base, Qwen/Qwen2.5-Math-PRM-7B,
Qwen/Qwen2.5-Math-7B-Instruct (exists, rev ef9926d7). Check vllm in the container (`python -c "import vllm"`);
if missing, report: either a wheel in the wheelhouse or an HF-generate fallback (ask in thread before changing).
1. `python prepare_prompts.py --n 300 --seed 0 --out $W/inputs/prompts.jsonl` (login node). Report the columns line.
2. Smoke first (all GPU scripts): `gen_rollouts.py --limit 4`, `prm_score.py` on that output, `mc_reference.py --limit 3`
   into $W/smoke/. Report ROLLOUT_REPORT.json and timings. Then full runs into $W/rollouts, $W/prm, $W/mc.
   Budget estimate: rollouts + PRM < 2 GPU-h, MC 3-6 GPU-h. Stop and report if a smoke projects > 2x.
3. Telemetry (arm B input): treat $W/rollouts/answers.json as a ProcessBench-type answers file (fields uid, question,
   steps, group). Build V3/V4 with make_variants_v34.py logic (group = qid gives the V4 donors; no label is read).
   Run C, V3, V4 through the ssl_one_experiment_v1 job (driver -> bank -> extract_steps GATE PASS) with
   BENCH name `vppo`. Adapting common.sh input paths is allowed; the builders and extract_steps stay unchanged.
4. Copy STEPS_vppo_{C,V3,V4}.npz + sidecars to C:\Users\omris\TAU\hd_collection_data\vppo_first_error_v1\.
5. PC: run Stage 0 driver on them -> `SYNCAL_FIRST_ERROR.json` ({uid: index}); then
   `python metrics.py --mc MC_REFERENCE.json --prm PRM_SCORES.json --syncal SYNCAL_FIRST_ERROR.json --out METRICS.json`.
6. Upload all raw outputs (rollouts/, prm/, mc/, steps, runs manifests, METRICS.json) to
   gdrive:hallucination_detection/cluster_results/vppo_first_error_v1/ and md5-check. Commit JSON/MD results to the branch.
7. Report to the thread: ROLLOUT_REPORT, MC counts, METRICS.json (A vs B, CIs, go rule), Drive path, commits.

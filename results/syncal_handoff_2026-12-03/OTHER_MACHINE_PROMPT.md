# Prompt for the agent on the other machine (2026-12-03)

Paste everything below the line into the agent (Claude Code or Codex) on the other machine.

---

You are catching up on work done on Omri's Mac between 2026-11-19 and 2026-12-03 (HISTORY Steps 530-539, the
"SynCal" line). Your job in this session is to **fetch it, verify it, read it and report back**. Do not start new
experiments, do not change any frozen file, and do not merge this line into your own branch until Omri says so.

## Where the material is

None of it is on GitHub yet, except the base branch. There are three parts:
1. **Git history.** The branch `claude/ssl-step-threshold-2026-11-19` and 67 tags are in a git bundle on Google
   Drive. The branch head is the commit of the tag `syncal-handoff-prompt-v1`. The bundle needs the GitHub branch `claude/raw-null-gate-2026-10-30` (commit `f446884e`)
   as its base.
2. **Files outside git.** 360 files (660.8 MB): npz inputs, label copies, the telemetry bundle
   `local_cache/rz_bundle_a424b15d`, and untracked npz files. They are listed with sha256 hashes in
   `results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt`.
3. **Uncommitted docs.** HISTORY Steps 530-533, four PROGRESS entries and some LESSONS/Research_Directions text were
   written on the Mac by other sessions and never committed. They are in `working_tree_docs/`: the full Mac copies
   of the four files, plus a `.uncommitted.diff` for each.

All three are in one Drive folder, with the same layout as the repository:
`gdrive:hallucination_detection/syncal_handoff_2026-12-03/` (in the Drive UI: My Drive > hallucination_detection >
syncal_handoff_2026-12-03).

## Step 1: a separate worktree with the branch

Work in a new worktree, not in your current checkout. From your repository:

```
git fetch origin claude/raw-null-gate-2026-10-30
git cat-file -t f446884e9ffe644acc4cccb7afc14c6463614a2d
```

The second command must print `commit`. Then download only the bundle, either with rclone or from the Drive UI, to
a folder outside the repository:

```
rclone copy gdrive:hallucination_detection/syncal_handoff_2026-12-03/results/syncal_handoff_2026-12-03/git <DOWNLOAD_DIR>
git bundle verify <DOWNLOAD_DIR>/syncal_line.bundle
git fetch <DOWNLOAD_DIR>/syncal_line.bundle "refs/heads/claude/ssl-step-threshold-2026-11-19:refs/heads/claude/ssl-step-threshold-2026-11-19" "refs/tags/*:refs/tags/*"
git worktree add <WORKTREE_DIR> claude/ssl-step-threshold-2026-11-19
```

Check that `git -C <WORKTREE_DIR> rev-parse HEAD` and `git rev-parse "syncal-handoff-prompt-v1^{commit}"` print the
same commit.

If a tag name already exists locally with a different target, git refuses it. In that case, do not force it.
Report the name to Omri.

## Step 2: the files outside git

From the root of the new worktree:

```
rclone copy gdrive:hallucination_detection/syncal_handoff_2026-12-03 . --exclude MANIFEST_SHA256.txt --exclude "results/syncal_handoff_2026-12-03/git/**" --exclude "results/syncal_handoff_2026-12-03/working_tree_docs/**"
python results/syncal_handoff_2026-12-03/verify_manifest.py results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt
```

The check must end with `360 of 360 files OK`. Without rclone, download the folder from the Drive UI and copy its
contents into the worktree root; the paths inside it are repository paths.

Then run the frozen candidate's drift check, with a Python that has numpy and scipy:

```
python -B results/syncal_cgcp_frozen_v1_2026-12-03/freeze.py
```

It must print `No drift` and exit 0. If it fails, stop and report the output; do not fix anything.

## Step 3: the uncommitted docs

Download `results/syncal_handoff_2026-12-03/working_tree_docs/` to a folder outside the repository. Read the four
`.uncommitted.diff` files: they are the text the Mac has beyond the commit. Do not copy them into the worktree's
HISTORY.md or PROGRESS.md and do not commit them. That needs Omri's decision, and those files are CRLF prose logs
that git merges badly (CLAUDE.md, "Merging HISTORY.md or PROGRESS.md needs care").

## Step 4: what to read, in this order

1. `CLAUDE.md`, the two sections at the top: "Frozen candidate SynCal-corrected-global-cp-v1" and "Frozen recipe
   C4.U".
2. `PROGRESS.md`, the five entries from 2026-12-02 and 2026-12-03 at the top, then the four Mac-only entries in
   `PROGRESS.uncommitted.diff` (2026-11-22 to 2026-12-01).
3. HISTORY Steps 530-533 from `HISTORY.uncommitted.diff`, then Steps 534-539 at the end of the committed
   `HISTORY.md`.
4. `results/ssl_step_threshold_v1/email_2026-11-22/EMAIL_DRAFT_v2.md`: what SynCal is (L-SML + GAP, with tau
   calibrated self-supervised on corrupted copies of the dataset's own answers).
5. `results/syncal_day_review_2026-12-02/README.md`: the rigor review of Steps 532-537 and its audit table.
6. `results/syncal_cgcp_frozen_v1_2026-12-03/RECIPE.md`, then `CONFIRMATION_PROTOCOL_DRAFT.md` in the same folder.
7. The newest entries in `LESSONS.md` (committed, and `LESSONS.uncommitted.diff`).

## The versions you will meet

| version | where | status |
|---|---|---|
| SynCal (Steps 530-531 call it Rule C) | `results/ssl_step_threshold_v1/` | the frozen reference of this line |
| Step 530: 15 Rule C variants (five agents) | `results/pb_f1_search_v1/` | negative; two leads kept: location back-off, per-stratum tau |
| Step 531: synthetic benchmark v2 | `results/synthetic_benchmark_v2/` | negative |
| Steps 532-533: position correction at a fixed gate, recalibration | `results/ssl_position_correction_fixed_gate_dev_v1_2026-11-30/`, `results/ssl_position_recalibration_dev_v1_2026-12-01/` | negative results |
| Step 534: position-corrected global score at SynCal's count | `results/ssl_corrected_global_score_v1_2026-12-01/` | PB test +1.49 [-0.13, +3.18]; placebos do nearly as well (`RED_TEAM.md`) |
| Step 535: placebo mechanism, clean-host calibration | `results/ssl_placebo_mechanism_v1_2026-12-02/`, `results/ssl_clean_host_calibration_v1_2026-12-02/` | diagnostic |
| Step 536: full-answer clean-host calibration | `results/ssl_full_answer_clean_host_v1_2026-12-02/` | fails |
| Step 537: step-0 term + stable partition | `results/ssl_step0_stable_partition_v1_2026-12-02/` | +0.46 PB F1, not significant |
| Step 538: day review | `results/syncal_day_review_2026-12-02/` | review, no new experiment |
| **Step 539: `SynCal-corrected-global-cp-v1`** | `results/syncal_cgcp_frozen_v1_2026-12-03/` | **frozen confirmation candidate**: PB test +2.22 [+0.33, +4.21] vs SynCal, PRMB +0.01 |

Take each number from the file named in the row, not from this table. Every number in this line is development
evidence: both halves of both benchmarks were read many times, and the Step 539 candidate is the top of at least 35
variants. Never call any of them confirmed. The confirmation protocol is a draft that waits for Omri's approval and
his choice of untouched data.

## Rules while you work

- Read `docs/AGENT_OPERATING_CONTRACT.md` and the "Standing rules" table at the top of `LESSONS.md` first.
- Do not read any benchmark label file beyond what the steps above run. `freeze.py` reads no labels.
- Never run `git sparse-checkout add/set/reapply`.
- Do not push, and do not upload anything, unless Omri asks.
- If your own line has a step with the same number (530-539), keep both and tag the headings; do not renumber
  (CLAUDE.md, "Two working lines share the numbering").

## What to report back to Omri

1. Whether Steps 1-2 passed: the head commit, the number of tags fetched (67 expected), the manifest result, the drift-check output.
2. A short summary of the SynCal line, in plain language: what SynCal is, what each step tried, what was frozen, and
   what is still open.
3. Where it overlaps or conflicts with the work on your machine: the same step numbers, the same result folders, or
   frozen recipes that your line changed or depends on.
4. Anything that failed or looked inconsistent, quoted exactly.

# Drive backup of the SynCal line's files outside git (2026-12-03)

At Omri's request (2026-12-03) these files were copied to a dedicated Google Drive folder, so they can be moved to the
other machine:

`gdrive:hallucination_detection/syncal_handoff_2026-12-03/`

The Drive folder keeps the repository-relative paths, so copying it into a checkout's root restores every file in
place.

## What is in it

`files.txt` lists the 360 files (660.8 MB), and `MANIFEST_SHA256.txt` holds their sha256 hashes. They are:
- **The 10 folders with no tracked file** that the SynCal recipes (Steps 530-537) load. Their code and docs are now
  also in git (commit 6f820938). Drive also holds their data: npz files and the benchmark label copies.
  - Among them are the two frozen inputs of `SynCal-corrected-global-cp-v1`:
    `ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_<bench>_C.npz` and
    `ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json`.
- **The gitignored bundle** `local_cache/rz_bundle_a424b15d`.
- **Untracked npz files in tracked folders:**
  - Step 534's `FROZEN_*.npz`;
  - `claude_review_codex_integration_2026-12-01/*_arm_scores.npz`;
  - the `RULES_*.npz` and `*PHASE1_TEST_FLAGS.npz` files of `ssl_step_threshold_v1`.

## Restore on another machine

From the repository root:

```bash
rclone copy gdrive:hallucination_detection/syncal_handoff_2026-12-03 . --exclude MANIFEST_SHA256.txt
```

```bash
shasum -a 256 -c results/syncal_handoff_2026-12-03/MANIFEST_SHA256.txt
```

```bash
.venv/bin/python -B results/syncal_cgcp_frozen_v1_2026-12-03/freeze.py
```

The last command is the frozen candidate's drift check. It should print "No drift".

## Verification at upload

`upload.log` and `check.log` hold the rclone output. `rclone check --one-way` compared every listed file with its
Drive copy.

# Request to the computer with AIRCC access: raw bank files for R1 on Socratic and Hard2Verify (2026-11-07)

From the Mac session on branch `claude/rigorous-recipe-2026-11-04`. Omri will paste this text over by hand.
Nothing here needs code from the Mac, a git push, or labels.

## What is needed

There are 16 files: FEATURES.npz and REWARDS.npz for each of the 8 cells below. These are the per-step bank files
the stored Socratic / Hard2Verify scores were built from (their `SCORES_<prm>.json` names these paths). Copy them as
they are, with no transform.

```
SHARED=/shared/cycle2_tau_averbuch_prj/omrisegev1
RC=$SHARED/bin/rclone
for B in socratic hard2verify; do
  for P in qwen_prm qwen_prm_72b pure_prm rlhflow_prm; do
    SRC=$SHARED/results/prm_boost_external_v1/full_${P}_${B}/bank_v2
    DST=gdrive:hallucination_detection/cluster_results/c4u_r1_external_inputs_v1/${B}/${P}
    $RC copy "$SRC" "$DST" --include "FEATURES.npz" --include "REWARDS.npz" --include "*.json" -v
  done
done
cd $SHARED/results/prm_boost_external_v1 && sha256sum full_*_{socratic,hard2verify}/bank_v2/{FEATURES,REWARDS}.npz \
  > /tmp/C4U_R1_SHA256SUMS.txt && $RC copy /tmp/C4U_R1_SHA256SUMS.txt gdrive:hallucination_detection/cluster_results/c4u_r1_external_inputs_v1/
```

- **Expected size:** small. Socratic is about 26,000 steps × 56 channels per PRM; Hard2Verify about 1,800 steps.
- **Do not upload anything else.** In particular, no gold labels.

## What the Mac does with them

- **Download.** Omri downloads the folder to `/Users/osegev/Desktop/hd_collection_data/c4u_r1_external_inputs_v1/`.
- **Transform.** The Mac applies the same global rank→normal transform as PRMBench's CAT34 bundle (`rank_gauss` in
  `auto_raw_plus_z.py`), then the answer-z.
- **Checks.** It verifies the files against the SHA256SUMS. It also verifies that their answer-z reproduces the stored
  `SCORES_<prm>_CHANNELS.npz` channels to 1e-6, and stops if not. Only then does the pre-declared protocol
  (`results/rigorous_recipe_v1/c4u_external_v1/PROTOCOL.md`, revision 2) run.

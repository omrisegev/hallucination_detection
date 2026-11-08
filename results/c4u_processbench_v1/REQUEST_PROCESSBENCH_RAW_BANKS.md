# Request to the computer with AIRCC access: ProcessBench raw banks for GSP (frozen C4.U) (2026-11-08)

From the Mac session on branch `claude/rigorous-recipe-2026-11-04`. Omri copies this text over by hand.
This machine only **copies and uploads files**. It does not fit, score or evaluate anything. The Mac runs GSP
(frozen recipe C4.U) on ProcessBench.

---

## 1. Why this is needed

Omri decided to move our external evaluation to ProcessBench, the standard benchmark in PRM papers. GSP has never
been run on it.

GSP's inputs are the R1 inputs: 18 columns built from the **raw** per-step values.
1. The PRM answer-z.
2. The raw PRM error probability (1 − reward), standardized over the dataset.
3. The 16 telemetry channels, each after a rank→normal transform over the dataset and then answer-z.

The Mac has the stored ProcessBench scores and channels for all 4 PRMs (`hd_collection_data/processbench_scores/`,
built 2026-10-20). Those channels are already normalized within each answer, so R1 cannot be built from them.

The raw bank (`FEATURES.npz`, `REWARDS.npz`) is on the Mac **only for Qwen-PRM-7B**, at
`processbench_raw/qwen_prm/bank_v3/`. The three other PRMs are missing.

---

## 2. What to collect

The source paths are written in each stored `SCORES_CHAIN_<PF>.json`, in its `"bank"` field.

| PRM (Mac name) | PF | AIRCC directory |
|---|---|---|
| qwen_prm_72b | qwen_prm_72b | `/shared/cycle2_tau_averbuch_prj/omrisegev1/results/prm_boost_processbench_v1/full_qwen_prm_72b/bank_v3/` |
| pure_prm | pure_prm | `/shared/cycle2_tau_averbuch_prj/omrisegev1/results/prm_boost_processbench_v1/full_pure_prm/bank_v3/` |
| rlhflow_prm | rlhflow_prm | `/shared/cycle2_tau_averbuch_prj/omrisegev1/results/prm_boost_processbench_v1/full_rlhflow_prm/bank_v3/` |
| qwen_prm_7b (check only) | qwen_prm | `/shared/cycle2_tau_averbuch_prj/omrisegev1/results/prm_boost_processbench_v1/full_qwen_prm/bank_v3/` |

From each directory take only `FEATURES.npz`, `REWARDS.npz` and `MANIFEST.json`. Each set is about 10 MB.
**Do not** take `external_telemetry.pkl`, which is about 1 GB per PRM.

Upload Qwen-PRM-7B's bank too. The Mac compares it with its local copy, which shows that all four come from the same
build.

### Step A. Check each bank on AIRCC (cheap, no labels)

For each of the four directories:
1. `sha256sum FEATURES.npz REWARDS.npz`. The FEATURES hash must equal `features_sha256` in that directory's
   `MANIFEST.json`.
2. In `MANIFEST.json`, confirm three fields:
   - `labels_read` is `false`;
   - `n_records` is 3400;
   - `n_failed_rows` is 0.
3. With numpy, confirm the layout. Qwen-PRM-7B on the Mac looks like this; the step count may differ per PRM
   tokenizer:
   - `FEATURES.npz` holds `names` (56,), `values` (n_steps, 56), `digit_active` (n_steps, 3), `offsets` (3401,),
     `uids` (3400,), `nonempty`, `nonempty_lengths`.
   - `REWARDS.npz` holds `uids` (3400,), `rewards` (n_steps,), `native_labels`, `nonempty_lengths`.
   - All 16 names below appear in `names`:
     `q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level, energy_innovation, top15_turnover,
     top50_js, dominant_freq16, bocpd_p0, realized_z, realized_drv, digit_alternative, digit_spread,
     digit_alternative_innovation`.

**If any check fails, stop and report it in the manifest. Do not upload that PRM's files.**

### Step B. Upload straight from the cluster

```bash
RC=/shared/cycle2_tau_averbuch_prj/omrisegev1/bin/rclone
SRC=/shared/cycle2_tau_averbuch_prj/omrisegev1/results/prm_boost_processbench_v1
DST=gdrive:hallucination_detection/cluster_results/c4u_processbench_inputs_v1
for PF in qwen_prm qwen_prm_72b pure_prm rlhflow_prm; do
  $RC copy "$SRC/full_$PF/bank_v3" "$DST/$PF/bank_v3" \
      --include FEATURES.npz --include REWARDS.npz --include MANIFEST.json -v
done
```

### Step C. Checksums and manifest

Upload two files to `DST`:
- `SHA256SUMS.txt`: one line per uploaded file, with paths relative to `DST`, e.g. `pure_prm/bank_v3/FEATURES.npz`.
- `MANIFEST.md`, short. For each PRM give:
  - the source path;
  - n answers and n steps;
  - the Step A results.

  Also list anything missing.

Final layout on Drive:

```
c4u_processbench_inputs_v1/
  qwen_prm/bank_v3/{FEATURES.npz, REWARDS.npz, MANIFEST.json}
  qwen_prm_72b/bank_v3/...
  pure_prm/bank_v3/...
  rlhflow_prm/bank_v3/...
  SHA256SUMS.txt
  MANIFEST.md
```

---

## 3. Do not

- **No fitting, scoring or evaluation here.**
- **No labels.** The ProcessBench gold is already in the repo (`results/prm_boost_processbench_v1/local/processbench_gold.json`).
- **No new inference** and no changes to anything on AIRCC.
- **No data in git.**

---

## 4. Where it goes on the Mac (the Mac session does this itself)

The Mac has rclone with the same `gdrive:` remote, so it downloads the folder itself. Omri only needs to tell the Mac
session: **"the ProcessBench banks are on Drive"**.

The Mac then does the following:
1. Download `c4u_processbench_inputs_v1/` into `/Users/osegev/Desktop/hd_collection_data/c4u_processbench_inputs_v1/`
   and verify `SHA256SUMS.txt`.
2. Check that Qwen-PRM-7B's uploaded bank matches the local `processbench_raw/qwen_prm/bank_v3/` byte for byte.
3. Place the three new banks next to it, as `processbench_raw/<PF>/bank_v3/`, which is the existing layout.
4. Check each bank against the stored scores in `processbench_scores/`, matching answers by `uids`:
   - same answers and steps;
   - `1 − rewards` has the same within-answer order as the stored `score__PRM`;
   - the answer-z of the 16 raw channels equals the stored channels on answers that are not constant.
5. Run frozen C4.U on R1 for the 4 PRMs. ProcessBench predictions follow from the flags:
   - the first flagged step is the predicted first error;
   - no flags means "no error".

   Score it with the repo's ProcessBench evaluator (`eval_processbench.py`, NC rule, F1 = harmonic mean of the
   accuracies on erroneous and on correct answers), against:
   - the PRM alone;
   - the Oct 22 fusion;
   - the published numbers.

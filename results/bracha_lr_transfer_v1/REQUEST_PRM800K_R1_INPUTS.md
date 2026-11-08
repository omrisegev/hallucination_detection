# Request to the computer with AIRCC access: PRM800K inputs for Bracha's LR on the current inputs (2026-11-08)

From the Mac session on branch `claude/rigorous-recipe-2026-11-04`. Omri copies this text over by hand.
This machine only **collects and uploads files**. It does not train or evaluate anything: the training and the
comparison run on the Mac, where the current label-free method (GSP) and the benchmark inputs are.

---

## 1. Why this is needed (read once, then go to section 3)

**Bracha's question (Oct 23 / Oct 29).** The PRMs were trained on labelled step-error data. Could that kind of
data fit the fusion weights (a logistic regression) instead of the label-free L-SML weighting?

**What was done on Oct 28** (`results/bracha_lr_transfer_v1/`, branch `origin/claude/bracha-lr-transfer-2026-10-28`,
commit `4b7fe864`, script `lr_transfer.py`, run on this machine):
- The Qwen training data is not public, so the LR was trained on **PRM800K**, the closest public set with human
  step labels. We used CROP's 8,000 PRM800K answers only so that the numbers stay comparable to the CROP paper.
- Problems whose question also appears in a test benchmark (823 problems) were removed from training, so the LR is
  never trained on a question it is tested on.
- Each step's inputs were 17 numbers: the PRM's score and 16 telemetry channels, **each z-scored within its answer**
  (we call this R0).
- One LR per PRM (4 PRMs) was trained and then applied unchanged to PRMBench, Socratic-PRMBench and Hard2Verify.

**Why it has to be re-run.** Since then the label-free method (GSP) uses different inputs, R1, 18 columns:
1. the PRM score z-scored within its answer (same as before);
2. the **raw** PRM error probability, standardized over the whole dataset (keeps the PRM's absolute level);
3. the 16 telemetry channels after one fixed rank→normal transform over the whole dataset, then z-scored within
   the answer.

So today's comparison is "LR on the old inputs vs GSP on the new inputs", which is not fair. Column 2 in particular
is information an LR could use well. The Mac will retrain the LR on R1 and also report TPR/FPR, which the old run did
not.

**What is missing on the Mac.** Everything about PRM800K: the stored scores, the stored channels, and, for R1,
the **raw** per-step channel values and raw PRM rewards (the stored channels are already answer-z'd, so R1 cannot be
built from them).

---

## 2. Definitions used below

- `PRMS` = `qwen_prm_7b qwen_prm_72b pure_prm rlhflow_prm`.
  - File-name form `PF` (sub5_all.py `PFILE`): `qwen_prm` for qwen_prm_7b; the other three keep their name.
- `D` = this machine's `hd_collection_data` (the folder `lr_transfer.py` reads through `sub5_all.DATA`).
- `SHARED=/shared/cycle2_tau_averbuch_prj/omrisegev1` on AIRCC; `RC=$SHARED/bin/rclone` (remote `gdrive:`).
- Drive destination: `gdrive:hallucination_detection/cluster_results/bracha_lr_r1_inputs_v1/` (call it `DST`).
- The 16 telemetry channels (the bank `N16`, in this order, as in `WEIGHTS.csv`):
  `q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level, energy_innovation,
  top15_turnover, top50_js, dominant_freq16, bocpd_p0, realized_z, realized_drv, digit_alternative,
  digit_spread, digit_alternative_innovation`.

---

## 3. The task

### Step A. Copy the files the Oct 28 run read (local, as they are)

For each `PF` in `qwen_prm qwen_prm_72b pure_prm rlhflow_prm`:

```
$D/crop_ares_v1/scores/SCORES_prm_${PF}_prm800k.npz            (+ any sidecar with the same stem, e.g. .json)
$D/crop_ares_v1/channels/SCORES_prm_${PF}_prm800k_CHANNELS.npz
$D/crop_ares_v1/scores/SCORES_sa_${PF}_prm800k.npz             (standalone mode; used by the old telemetry-only control)
$D/crop_ares_v1/channels/SCORES_sa_${PF}_prm800k_CHANNELS.npz
```

Plus once:

```
$D/crop_ares_v1/inputs_text/prm800k/answers.json
```

If a file is somewhere else (e.g. `sub5_all_v1/`), copy it from where `sub5_all.cab_dir` / `CHAN_DIRS` find it and
note the real path in the manifest. If one is missing, say so in the manifest; do not regenerate it.

### Step B. The list of removed training problems

Run the Oct 28 overlap function itself, so the Mac uses exactly the same 823 removed problems (the Mac does not have
the PRMBench / ProcessBench / DeltaBench / CRV question files it needs):

```python
# from results/bracha_lr_transfer_v1/ on commit 4b7fe864, with the same environment as on Oct 28
import json, lr_transfer as L
q8, bad, info = L.overlap()
old = json.load(open('OVERLAP.json'))
assert info == old, (info, old)                      # must reproduce the committed OVERLAP.json exactly
removed_uids = sorted(u for u, q in q8.items() if q in bad)
json.dump(dict(info=info, removed_answer_uids=removed_uids), open('PRM800K_OVERLAP_UIDS.json', 'w'), indent=1)
print(len(removed_uids), info['removed_answers'])    # the two numbers must match (2,559 on Oct 28)
```

`overlap()` only reads question texts; it does not touch any benchmark labels.

### Step C. The raw per-step bank files from AIRCC (this is the part R1 needs)

The PRM800K scores came from AIRCC "prm mode" jobs 293622-293686 with the bank built by job 293712, under the
experiment `prm_boost_crop_ares_benchmarks_v1`. For the Socratic / Hard2Verify cells the same kind of files were
`$SHARED/results/prm_boost_external_v1/full_<P>_<B>/bank_v2/{FEATURES,REWARDS}.npz`.

1. **Find them.** The SCORES file (or its json sidecar) of each PRM800K cell records the bank path it was built from.
   Use that path. If it is not recorded, search:
   ```
   find $SHARED/results -path '*prm800k*' \( -name FEATURES.npz -o -name REWARDS.npz \) 2>/dev/null
   find $SHARED/results/prm_boost_crop_ares_benchmarks_v1 -maxdepth 3 -type d 2>/dev/null | head -50
   ```
   You need the **prm-mode** cell of each of the 4 PRMs (the PRM's own backbone telemetry), not the standalone one.
2. **Check the format** (same as the external files the Mac already has):
   - `FEATURES.npz`: `names` (56,), `values` (n_steps, 56) float64 raw values, `digit_active`, `offsets`, `uids`,
     `nonempty`, `nonempty_lengths`.
   - `REWARDS.npz`: `uids`, `rewards` (raw PRM reward per step), `native_labels`, `nonempty_lengths`.
   - All 16 N16 names above must be in `names`.
3. **Consistency check (please run it; it is cheap).** For each PRM, on the answers in `SCORES_prm_${PF}_prm800k_CHANNELS.npz`:
   the within-answer z-score of the 16 raw `values` columns must equal that file's `channels__N16` to about 1e-6, and
   1 − `rewards` must give the same within-answer order as the stored PRM score. Align by `uids`, use only the
   non-empty steps, and use the same z-score as `E.answer_z` (population SD; constant answers give 0). Write the max
   absolute difference per PRM into the manifest. **If it does not match, stop and report**; do not upload a
   mismatched bank.
4. **Upload straight from the cluster** (no local hop, as in CLAUDE.md):
   ```
   $RC copy "<bank dir of PRM P>" "$DST/bank/<P>" --include "FEATURES.npz" --include "REWARDS.npz" --include "*.json" -v
   ```
   with `<P>` = `qwen_prm_7b`, `qwen_prm_72b`, `pure_prm`, `rlhflow_prm` (the Mac's names, not `PF`).

### Step D. Checksums and manifest

- `SHA256SUMS.txt`: one line per uploaded file, with its path relative to `DST`.
- `MANIFEST.md`, short:
  - the source path of every file;
  - n answers / n steps per file;
  - the Step B assert and the two counts;
  - the Step C check, as max abs differences per PRM;
  - anything missing.

Upload both to `DST`.

### Final layout on Drive

```
bracha_lr_r1_inputs_v1/
  crop_ares_v1/scores/SCORES_{prm,sa}_<PF>_prm800k.npz (+ sidecars)
  crop_ares_v1/channels/SCORES_{prm,sa}_<PF>_prm800k_CHANNELS.npz
  crop_ares_v1/inputs_text/prm800k/answers.json
  bank/<P>/FEATURES.npz, REWARDS.npz, *.json          (P = qwen_prm_7b, qwen_prm_72b, pure_prm, rlhflow_prm)
  PRM800K_OVERLAP_UIDS.json
  SHA256SUMS.txt
  MANIFEST.md
```

**Expected size:** small. About 70,700 steps × 56 channels per PRM, so roughly 30-40 MB per PRM and about 200 MB in
all.

---

## 4. Do not

- **No training or evaluation here.** Do not train or apply any LR on this machine. The Mac trains and evaluates, on
  the same code that produced GSP's numbers.
- **No test-set labels.** Do not upload labels or scores of PRMBench, Socratic, Hard2Verify or any other test
  benchmark. PRM800K's own step labels are the LR's training labels, so they are needed and allowed.
- **No new inference** and no changes to anything on AIRCC.
- **No data in git.** Do not commit or push the data files. If you commit `MANIFEST.md`, do it on a branch of its
  own.

---

## 5. Where to put the data for the Mac (Omri, after the upload)

Download `bracha_lr_r1_inputs_v1/` from Drive to the Mac and place it like this:

| From Drive | To the Mac |
|---|---|
| `crop_ares_v1/` (its contents) | `/Users/osegev/Desktop/hd_collection_data/crop_ares_v1/`, with the same sub-paths, so the Oct 28 loaders find the files unchanged |
| `bank/`, `PRM800K_OVERLAP_UIDS.json`, `SHA256SUMS.txt`, `MANIFEST.md` | `/Users/osegev/Desktop/hd_collection_data/bracha_lr_r1_inputs_v1/` |

Then tell the Mac session: "the PRM800K files are in place".

## 6. What the Mac does with them

1. **Checksums and the manifest.** Verify the SHA256SUMS and read the manifest's checks.
2. **Parity first.** Rebuild the Oct 28 LR on R0, the same 17 inputs and the same 823 removed problems. It must
   reproduce `RESULTS.csv` (LR_a_clean on PRMBench, Socratic and Hard2Verify) and `WEIGHTS.csv` to 1e-6. Otherwise
   stop.
3. **Build R1 on PRM800K** exactly as for the test sets:
   - the raw probability column is standardized over PRM800K;
   - the rank→normal transform is fitted on PRM800K's own raw values;
   - no test data is used for training.

   Each test set gets its own R1 transform, without labels, the same access GSP has.
4. **Train and apply.** Train the LR on R1 (same grouped CV for C) and apply it to PRMBench, Socratic-PRMBench and
   Hard2Verify. Score it with the GAP count and with its own threshold (probability > 0.5).
5. **Report.** Official metric, within-answer AUC and **TPR/FPR** (positive = a correct step, as in the PRISM
   paper), against GSP, the PRM alone, the Oct 22 fusion and PRISM's published point.
6. **Write-up.** The result goes into section 1 of the advisor email.

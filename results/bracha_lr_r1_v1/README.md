# Supervised LR on the GSP inputs (R1) vs the frozen label-free GSP (C4.U), in-domain

Run 2026-11-08. CPU only, stored per-step scores, no inference, no GPU. Development data (PRMBench and Socratic
have been inspected many times); nothing here is confirmation evidence.

## Why

`results/supervised_budget_v1/` compared a supervised LR with label-free fusion, but its LR used the OLD inputs
R0 = [PRM answer-z, 16 answer-z channels] (17 cols) and the comparison arm was the older AUTO fusion. GSP (frozen
C4.U) now runs on R1 = [PRM answer-z, raw PRM error probability standardized over the cell, 16 channels after a
cell-level rank->normal then answer-z] (18 cols). This run puts LR on the same R1 inputs and compares it with GSP on
the same test answers.

## What was run (`lr_r1.py`)

- Cells: {prmbench, socratic} x {qwen_prm_7b, qwen_prm_72b, pure_prm, rlhflow_prm}, loaded with
  `c4u_external_v1/run.py: load_cell(bench, prm, gates=False)`.
- Splits: budget.py's exactly (imported, not re-typed): 20 reps, seed 20261101 + rep, problem groups split 50/50 into
  a labelled pool and a test half; k answers drawn from the pool (PRMBench: non-control answers; LR trained on
  `c.keep` steps). Budgets k = 50 and k = all of the pool (mean 3,093 answers / 41,820 steps on PRMBench,
  1,495 answers / 12,992 steps on Socratic).
- LR: budget.py's `lr()` = StandardScaler + LogisticRegression(C=1, class_weight='balanced', lbfgs, max_iter 3000).
  Same draws for the R0 and R1 arms.
- Flags for LR: (i) GAP count on the LR score; (ii) LR's own threshold, predicted error probability > 0.5.
- Reference arms on the same test half each rep: PRM alone (answer-z of the PRM risk + GAP, as budget.py),
  Oct 22 fusion (`c.arms['CHAIN_N16']` + GAP; present in all 8 cells), GSP = `FU.c4u(c, X, ab)` fitted once
  label-free on the whole cell, with its own count (`r['flags']`) and with its ranking + GAP.
- Metrics: `run.py stats` + `row_metrics` on `ans_eval & test_half`: official (PRMBench PRMScore; Socratic official
  x100), within-answer AUC, TPR, FPR (positive = a VALID step, PRISM convention), plus TNR/FNR/precision/pooled AUROC/
  flag counts in RESULTS.json.

## Access

- LR arms use k labelled in-domain answers. GSP and CHAIN use no labels.
- R1's cell-level parts (column 1 standardization over all steps of the cell, and the rank->normal of the 16 raw
  channels over all steps of the cell) were computed once over the WHOLE cell without labels, including the test
  half. That is the same unlabelled access GSP itself has (it is also fitted on all answers, test half included).
  The LR's own StandardScaler is fitted on the labelled training steps only.

## Parity (all passed; 1,808 gated checks, max difference 0.0)

- BUDGET.csv reproduced bit for bit: LR17 PRMScore_GAP and within-AUC for every rep at k = 50 and k = all, and the
  PRM column, in all 8 cells (n_answers and n_steps of each draw also match). Each also equals row_metrics' value.
- GSP own count on all answers reproduces FIXED.json 'C4.U' official, within_auc, TPR, FPR (difference 0) in all 8 cells.
- Loader alignment asserted: budget.py's `S1.Cell` and `run.load_cell` give the same answer ids/order, offsets,
  labels, keep mask, PRM answer-z and problem groups.
- One definitional difference (recorded, not a failure): the task's R0 = `[X[:,0], E.channels(c,'N16')]` is NOT what
  budget.py feeds LR17. budget.py re-applies `answer_z` to the stored channels. On Socratic this changes nothing
  (max 1.2e-7). On PRMBench the three digit channels are stored as answer-z over their ACTIVE steps only (inactive = 0),
  so re-z-scoring over all steps moves them (max abs 0.42-0.84 on about 0.1% of steps; the other 13 columns are equal).
  The LR-R0 arm uses budget.py's own matrix, which is why it reproduces BUDGET.csv exactly.

## Outputs

- `RESULTS.json`: per cell, arm, budget: mean over 20 reps and per-rep values of every metric; win counts of each LR
  arm against GSP own count and GSP rank+GAP on official and within-AUC (lr_better, tie, mean_diff).
  Reference arms are stored once ('reference (budget-independent)').
- `TABLES.md`: means. Win column format: official wins / within-AUC wins (out of 20).
- `cells/*.json`: per-cell raw output, parity checks, LR coefficients per rep.

## Runtime

About 50-62 s per cell; whole run 120 s wall with 4 worker processes (`python lr_r1.py all --workers 4`, `run.log`).

## Caveats / not done

- Rep-to-rep spread mixes the label draw and the test split; it is not a CI for one fixed test set.
- No category breakdown, no bootstrap CI and no Hard2Verify cell were run (not requested).
- LR's p > .5 threshold with balanced class weights flags many more steps than GAP (lower TPR and lower FPR), so its
  official score depends on the benchmark's balance between the two; it is a different operating point, not a
  better ranking (within-AUC is identical to the GAP row).

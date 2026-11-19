# Rule C confirmation on the PRMBench test side: frozen protocol

Written 2026-11-19, before any PRMBench test-side label was read by this work. Requested by Omri. One run.

## Caveat on the data

The PRMBench test side of `W/inputs/SPLIT.json` (3,470 answers, 353 question groups) has already been scored once
in earlier work on this split, for other methods. Rule C has never been run on it. This is a weaker confirmation
than the ProcessBench run.

## What is frozen

- **Rule C**, the same code path as the ProcessBench run (`PROTOCOL.md`):
  - GAP flags on the dev-fitted L-SML step score;
  - keep a flag only where the dev-fitted global step score sg > tau;
  - an answer with no flag left has 0 flags.
- **tau = 2.03531** (beta = .46). It was chosen on the PRMBench dev pseudo-benchmark and is recomputed at full
  precision from `agentS2/out/RULES_prmbench.npz`. It is transferred, not re-chosen on test.

## Arms

| arm | access |
|---|---|
| C | label-free |
| no gate (GAP everywhere) | label-free |
| answer-score gate at pi-hat (Jaffe 2015 third moment on the test pool) | label-free |
| answer-score gate at the true pi | uses labels; context only |

## Endpoints

- **Primary:** official PRMScore of C minus no gate, on the full test side. Paired 95% CI from a 2,000-draw
  bootstrap over question groups. No gate is the comparator because it was the best label-free arm on dev.
- **Success:** the lower CI bound is above 0.
- **Secondary (reported, not used for the decision):**
  - C vs the pi-hat gate;
  - C vs the true-pi context arm;
  - each hash half of the test groups (salt 'testhalf');
  - TPR and FPR of erroneous steps, flag rate, share of answers with 0 flags.

## Procedure

1. `prmbench_phase1_labelfree.py`: reads no label. It saves the flags of every arm and their sha256, after
   asserting that it reproduces the frozen dev flags exactly.
2. `prmbench_phase2_evaluate.py`: checks the hash, reads the labels, and evaluates once.

Nothing is changed after phase 2.

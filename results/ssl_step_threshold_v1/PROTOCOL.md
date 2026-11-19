# Rule C confirmation on the ProcessBench test side: frozen protocol

Written 2026-11-19, before any test-side label was read. Authorized by Omri ("Yes, freeze and run"). One run.

## What is frozen

- **Rule C** (agentS2, dev only, best of 3 variants; selected among 15 rules from 5 agents):
  - Location: GAP flags on the method-of-record L-SML step score.
  - Filter: keep a GAP flag only where the global step score sg > tau.
  - An answer with no surviving flag predicts "no error" (-1).
- **Everything is fitted on the dev pool**, exactly as in agentS2:
  - L-SML step map;
  - AnswerModel RankGauss and step weights Wg;
  - the orientation of sg.
- **tau = 1.40236** (beta = .51). It is recomputed at full precision from `agentS2/out/RULES_processbench.npz`.
- **The test side has no synthetic children**, so tau is transferred from dev. It is not re-chosen on test. This tests
  the frozen threshold, not a re-run of the self-supervised selection on new data.

## Data

ProcessBench test side of `W/inputs/SPLIT.json`: 1,705 answers, 1,419 question groups, 12,994 steps. Never used before.

## Arms

| arm | access |
|---|---|
| C | label-free |
| reference: answer-score gate at pi-hat (Jaffe 2015 third moment, 17 answer features z-scored on the test pool) | label-free |
| no gate (GAP everywhere) | label-free |
| context: answer-score gate at the true pi | uses labels; context only |

## Endpoints

- **Primary:** PB official average F1 of C minus the pi-hat reference, on the full test side. Paired 95% CI from a
  2,000-draw bootstrap over question groups.
- **Success:** the lower CI bound is above 0.
- **Secondary (reported, not used for the decision):**
  - the same difference on each hash half of the test groups (salt 'testhalf');
  - C vs no gate;
  - C vs the true-pi context arm;
  - SLA, accuracy on erroneous and on clean answers, share of answers with 0 flags.

## Procedure

1. `phase1_labelfree.py`: reads no test label. It saves the flags of every arm and their sha256 in
   `out/PHASE1_INFO.json`. It first asserts that the transfer code reproduces the frozen dev flags exactly.
2. `phase2_evaluate.py`: checks the hash, reads the test labels, and evaluates once.

No arm, threshold or endpoint is changed after phase 2. PRMBench test is not part of this run.

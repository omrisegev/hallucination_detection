# Seam mask + no despike (2026-12-20): NO-GO

**What happened.** I dropped "seam" tokens (the scoring model wanted a newline there, the text did not have one) from
every step readout and removed the realized_z step-0 despike, then re-ran the frozen method of record on both halves.
ProcessBench test hit@1 rose by +1.16 points, but its 95% CI [-0.18, +2.46] includes 0, so under the pre-registered
rule (`PREREG.md`) the verdict is **NO-GO**. PRMBench test PRMScore moved by -0.18 (inside the -0.3 allowance).

CPU only, PC. Approved by Omri in the project thread (2026-12-20). Labels were read only for scoring.

## Checks before reading FIX

| Check | Result |
|---|---|
| Unchanged builder (index-list rewrite) vs stored `STEPS_*_C.npz`, all rows | PASS: PB max diff 2.4e-7 (3,400 answers, 25,697 steps); PRMBench 2.3e-7 (6,969 / 94,203); top-48 tables, stats, 5 step channels, digit_active all equal |
| Index-list code vs the original external_banks_v4 functions | 0.0 difference |
| BASE reproduces the stored method of record | PASS: PRMBench test 68.05, full 68.26; PB full SLA 38.62 |
| Token alignment (provided token == top-1) | PB 88.0%, PRMBench 76.0% |

## Seam share (share of step tokens that are seams; `steps/STEPS_*_FIX.build.json`)

| Step index | 0 | 1 | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|---|---|
| ProcessBench | 1.31% | 0.78% | 0.45% | 0.49% | 0.46% | 0.54% | 0.67% |
| PRMBench | 0.30% | 1.18% | 1.16% | 1.08% | 1.12% | 1.14% | 1.20% |

Steps whose tokens were all seams (kept unchanged): PB 0, PRMBench 1.

## Results (BASE = stored tables, FIX = seam mask + no despike; delta = FIX - BASE; paired group bootstrap, 2000, seed 0)

ProcessBench, wrong answers (dev 1,095, test 1,126):

| Metric | Dev BASE | Dev FIX | Dev delta [95% CI] | Test BASE | Test FIX | Test delta [95% CI] |
|---|---|---|---|---|---|---|
| hit@1, pooled (go metric) | 35.43 | 35.98 | +0.55 [-0.55, +1.68] | 36.86 | 38.01 | **+1.16 [-0.18, +2.46]** |
| hit@1, macro over 4 subsets | 37.75 | 38.26 | +0.51 [-0.85, +1.77] | 40.13 | 40.92 | +0.80 [-0.92, +2.51] |
| SLA of GAP first flag (macro) | 38.23 | 38.71 | +0.48 [-1.15, +2.18] | 38.69 | 40.54 | +1.84 [+0.08, +3.60] |
| early alarm (flag before first error) | 37.63 | 37.99 | +0.37 [-1.18, +1.75] | 35.70 | 34.81 | -0.89 [-2.38, +0.71] |
| argmax at step 0 (wrong answers) | 10.96 | 11.14 | +0.18 [-1.10, +1.41] | 11.10 | 11.10 | 0.00 [-1.08, +0.99] |
| argmax at step 0 (all answers) | 19.23 | 18.64 | -0.59 [-1.69, +0.48] | 18.71 | 18.30 | -0.41 [-1.43, +0.54] |

PRMBench:

| Metric | Dev BASE | Dev FIX | Dev delta [95% CI] | Test BASE | Test FIX | Test delta [95% CI] |
|---|---|---|---|---|---|---|
| official PRMScore | 68.33 | 68.01 | -0.31 [-0.64, +0.01] | 68.05 | 67.87 | **-0.18 [-0.52, +0.17]** |

Go rule: PB test hit@1 CI lower bound > 0 (-0.18: fails) AND PRMBench test delta >= -0.3 (-0.18: passes) -> **NO-GO**.

Notes, not part of the verdict: the test SLA gain (+1.84, CI above 0) is a secondary metric and was not the
pre-registered go metric; the step-0 argmax share among wrong answers did not change, so the step-0 spike of the
wrong answers is not explained by seams. L-SML chose K = 5 groups for FIX on PB test (K = 4 for BASE and on dev).
The two changes were tested together, so their separate effects are unknown.

## Files

- `PREREG.md` brief + clarifications fixed before evaluation (hit@1 pooled primary).
- `build_steps.py` one-pass BASE/FIX rebuild with the parity gate; `evaluate.py` repro / dev / test stages.
- `RESULTS.json` all numbers (reproduction, dev, test, verdict).
- `steps/STEPS_{processbench,prmbench}_FIX.build.json` build info (parity, seam shares). The FIX `.npz` tables are not
  in git (40 MB / 96 MB): Drive `gdrive:hallucination_detection/cluster_results/seam_mask_2026-12-20/`.

Rerun: `python -B build_steps.py <bench> <raw.pkl> <stored STEPS_<bench>_C.npz> steps/STEPS_<bench>_FIX.npz
<Qwen2.5-Math-7B-Instruct tokenizer.json> --workers 3` (about 25 min each), hard-link the two tables as
`W_fix/steps/STEPS_<bench>_C.npz`, then `python -B evaluate.py repro`, `dev`, `test`.

# SynCal-corrected-simple-v1: one score, one threshold

Frozen on 2026-12-03 as an **alternative** candidate, next to `SynCal-corrected-global-cp-v1`
(`../syncal_cgcp_frozen_v1_2026-12-03/`). Omri's decision: "כן, תקפיא אותה כמועמד חלופי"
("Yes, freeze it as an alternative candidate"). This is a development candidate and is not confirmed.

## Why

Omri found the CGCP candidate too tailored. It borrows SynCal's count and adds a change point. This recipe keeps only
one score and one threshold, and calibrates the threshold on the synthetic pairs alone.

## The rule

1. **Score.** For every step, compute G, the position-corrected global score. It uses the frozen CGCP parameters, which
   were fitted without labels on the dev half:
   `G = rankgauss(center_trio(raw, off, table), act, refs_corrected) @ weights_corrected`.
2. **ProcessBench.** Flag every step with G > TAU. The prediction is the first flagged step, or -1 if nothing is
   flagged.
3. **PRMBench.** Flag a step when GAP selects it (SynCal's head 1: the largest gap in the answer's sorted
   within-answer scores, at most ceil(n/2) steps) **and** G > TAU.

There is no count borrowed from SynCal, no change point and no position-specific rule. Neither the parameters nor the
threshold read a correctness label.

## The threshold

TAU is SynCal's own synthetic calibration rule, applied to G (see `calibrate.py`).
- **Synthetic pairs.** These are SynCal's dev synthetic pairs: V3 changes the last number of step k by ±1, and V4
  replaces step k with another answer's step to the same question.
  - The pseudo-clean prefix is the parent's steps 0..k. The pseudo-wrong prefix is the child's steps 0..k.
- **Search.** tau is the (1-beta) quantile of the reference scores, with beta from 0 to 1 in steps of .01. The beta
  with the largest pseudo-metric wins, and ties go to the larger beta.
  - **PB:** the reference is all pseudo-clean steps. The pseudo-metric is ProcessBench average F1 of the first flag.
  - **PRMB:** the reference is the pseudo-clean steps that GAP selects. The pseudo-metric is PRMScore, with the error at
    step k.

| Benchmark | Synthetic pairs | beta | TAU | Pseudo-metric at max |
|---|---|---|---|---|
| ProcessBench | 2,111 | .23 | 1.5396525250429214 | 26.17 |
| PRMBench | 6,907 | .49 | 1.856337043532685 | 58.35 |

Source: `CALIBRATION.json`. `calibrate.py` recomputes both values and asserts that they match to 1e-12.

## Development evidence (dev half, already read; not confirmed)

- **Comparison.** A paired question-group bootstrap with 2,000 draws and seed 20261118. Omri's bar is a one-sided
  share ≤ 0 below 5%.

| Benchmark | Metric | This recipe | SynCal | vs SynCal [95% CI] | share ≤ 0 | CGCP candidate |
|---|---|---|---|---|---|---|
| ProcessBench dev (1,695 answers) | F1 | 46.90 (1,148 opened) | 43.64 | +3.26 [+0.93, +5.62] | .003 | 47.14 |
| PRMBench dev (3,499 answers) | PRMScore | 69.03 (5,819 flagged steps) | 68.91 | +0.12 [-0.05, +0.30] | .095 | 68.92 |

- **Sources:** `dev_evidence/onescore.json` (PB, the arm `G synthetic tau`) and `dev_evidence/onescore_prmb_rules.json`
  (PRMB, the arm `GAP and crossing synthetic tau`). These scripts read dev labels, so they are evaluation code, not
  part of the recipe.
- **Selection caveat.** About 10 variants were tried on the same dev half, and this rule was picked from them. Both
  dev halves had been read many times before. The figures above are development evidence.
- **Variants that lost on dev:**
  - PB: the combined scores, and the peak or the change point alone.
  - PRMB: the threshold alone without GAP (-2.27), the first crossing alone (-5.47) and the peak alone (-3.63).
  - Sources: `dev_evidence/onescore*.json` and `dev_evidence/simplify.json`.
- **Test half.** The freeze applied the recipe to the test half only as telemetry. It opens 1,177 PB answers and flags
  6,028 PRMB steps. No test label was read for this recipe.

## Files

| File | Role |
|---|---|
| `simple.py` | The recipe. It imports the frozen CGCP `recipe.py` and `PARAMS_<bench>.npz`, and refuses to run if their hashes drift. |
| `calibrate.py` | Recomputes TAU from the synthetic pairs. It uses the untracked `phase1.py` and the replay snapshot, for calibration only. |
| `CALIBRATION.json` | beta, TAU, the pseudo-metric curves and the label audit. |
| `freeze.py`, `FROZEN_SIMPLE.json` | Freeze record and drift check. It covers the flag, prediction and score hashes on both halves of both benchmarks. |
| `audit.py` | Copy of the CGCP label-isolation audit. |
| `dev_evidence/` | The dev evaluation scripts and JSON behind the table above. They read dev labels. |

Drift check: `.venv/bin/python -B results/syncal_simple_frozen_v1_2026-12-03/freeze.py`. It exits 1 on any change.

## Do not change

Do not change G, the borrowed CGCP parameters, TAU, the PB first-flag rule or the PRMB GAP-and-threshold rule. Any
change gets a new recipe id.

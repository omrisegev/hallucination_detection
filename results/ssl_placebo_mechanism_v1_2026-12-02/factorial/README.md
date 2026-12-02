# Factorial decomposition: column content vs re-fitted head-2 weights (dev only, 2026-12-02)

**Answer.** Neither factor alone produces the ProcessBench (PB) dev gain of +2.24. With SynCal's weights held fixed,
the corrected columns give +0.97. With the original columns, the corrected fit's weights give +0.74. The remaining
+0.53 is their interaction. The content part carries no information from the position table: under SynCal's fixed
partition, the corrected columns give +1.32 and iid noise gives the same +1.32 (10 draws, SD 0.07). On PRMBench (PRMB)
it is the other way round: all of the -0.25 comes from content, and the corrected columns beat noise by +0.5.

Scope: dev side only, already-inspected data, label-using diagnostics (every metric below uses dev labels).
No test file, test label or test metric was touched: `G.full_pool`, `C.labels` and test `FROZEN_*` loads are replaced by
guards that raise.

## Design

- **Factor X (content of columns 2, 11, 12).** Original; real-table corrected; zero table; iid noise (5 seeds x zero or
  real table, the exact `part2_placebo.py` stream, with the test-length draws skipped by size); 20 permuted tables
  (same generator).
- **Factor W.** SynCal's w2 (equal to the free refit on the original matrix), or the w2 refitted on each X.
- **Score.** `RankGauss_X(X) @ W`. The RankGauss reference is the dev matrix X itself, as every fit in the method uses.
  RankGauss is per column, so the 13 unchanged columns are identical in every X.
  - The choice matters. RankGauss-ing the corrected columns against the original reference (a units mismatch) gives
    -0.96 (SynCal W) and +0.66 (real W), instead of +0.97 and +2.24.
- **Threshold.** `G.transfer` at SynCal's dev count: 1,143 answers (PB) and 5,444 steps (PRMB). All 502 cells per
  benchmark hit the count exactly, with no tie.
- **CIs.** Paired against SynCal's frozen flags: `Pos.Boot(groups, 2000, 20261118)`, `RA.score_flags`, `RA.diff_ci`.
- **Normalization.** None. Every fitted w2 has unit L2 norm. Spliced vectors are used as spliced; the count-matched
  threshold makes the flags invariant to a positive rescale.
- **Fixed partition.** This is the frozen L-SML called through the `groups=` argument it already has
  (`lsml_continuous_guarded` via `L.lsml`). The weight reconstruction is verbatim from `L.lsml_linear`. Given a fit's
  own partition, it reproduces that fit's free w2 to < 1e-9 (5 fits checked).

## Parity (all PASS, see `factorial.log`)

- SynCal dev: PB F1 43.6362; PRMScore 68.9099. These equal `RESULT_DEV.json` and the independent metric.
- Free refit on the original matrix: reproduces SynCal's w2, score2 and head2_input.
- Corrected arm: PB 45.8736, +2.2374 [0.606, 3.874]; PRMB 68.6612, -0.2488 [-0.432, -0.076]. Flags equal the frozen
  `corrected_global`, and the CIs equal `RESULT_DEV.json`.
- The zero, 10 noise and 20 permuted arms reproduce the `part2_placebo.json` dev deltas and w2 to < 1e-9.
- Channel names, from `L.N16` and the npz:
  - 0-5: q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level;
  - 6-10: energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0;
  - 11-12: realized_z, realized_drv;
  - 13-15: digit_alternative, digit_spread, digit_alternative_innovation.
- The partitions and weights quoted in the brief are confirmed.

## Table (dev)

"Trio" means columns 2, 11 and 12; "digits" means columns 13-15.

| arm | PB F1 | delta vs SynCal [95% CI] | PRMScore | K / key weights |
| --- | --- | --- | --- | --- |
| SynCal (original X, SynCal W) | 43.64 | - | 68.91 | K6; w9 .184, w10 .023, digits .236, trio .26/.17/.27 |
| corrected (real X, own refit) | 45.87 | +2.24 [+0.61, +3.87] | 68.66 | K4; w9 .035, w10 .044, digits .356 |
| **content only:** real X + SynCal W | 44.60 | +0.97 [-0.71, +2.56] | 68.63 | SynCal's |
| **weights only:** original X + real-fit W | 44.37 | +0.74 [-0.45, +1.93] | 68.93 | real fit's |
| real X, refit under SynCal partition | 44.96 | +1.32 [-0.24, +2.76] | 68.69 | K6; w9 .196, digits .276 |
| original X, refit under real partition | 43.18 | -0.46 [-1.23, +0.36] | 69.00 | K4; w9 .045, trio .33/.21/.34 |
| noise X under SynCal partition (10) | 44.86-45.06 | +1.23 to +1.42 (mean +1.32) | 68.11-68.18 | K6; trio ~0 |
| noise X + SynCal W (10) | 43.66-45.89 | +0.03 to +2.26 (mean +0.99, SD 0.64) | 67.88-68.35 | SynCal's |
| original X + noise-fit W (10) | 44.86-45.95 | +1.23 to +2.31 (mean +1.82) | 67.44-68.49 | trio ~0 |
| SynCal W, trio zeroed (no refit) | 44.74 | +1.10 [-0.51, +2.77] | 68.25 | trio 0 |
| real X, SynCal W, w9 := .035 | 45.71 | +2.08 [+0.49, +3.69] | 68.66 | one weight changed |
| real X, SynCal W, digits := .356 | 46.19 | +2.56 [+0.89, +4.24] | 68.64 | three weights changed |
| original X, SynCal W, w9 := .035 | 43.71 | +0.07 [-0.52, +0.70] | 68.94 | one weight changed |
| original X, SynCal W, digits := .356 | 43.75 | +0.11 [-1.01, +1.19] | 68.91 | three weights changed |
| zero X + own refit / SynCal W | 44.40 / 43.78 | +0.77 / +0.14 | 68.63 / 68.60 | K6; w9 .206, w10 .252 |
| permuted tables, bucket 0 kept (4/20), under SynCal partition | | +1.58 to +1.77 | | |
| permuted tables, other 16, under SynCal partition | | -0.36 to +0.82 (median +0.46) | | |

The full grid (13 X x 13 W, plus permutation, swap, edit and fixed-partition cells) is in `FACTORIAL_RESULT.json`.

## Effect estimates with paired CIs (`MECHANISM_RESULT.json`)

### PB, 2x2 decomposition

| term | estimate [95% CI] |
| --- | --- |
| content main effect | +1.23 [-0.01, +2.45] |
| weights main effect | +1.00 [-0.07, +2.05] |
| interaction | +0.54 [-1.08, +2.19] |

### PB, partition design

| term | estimate [95% CI] |
| --- | --- |
| content effect at SynCal's partition | +1.32 [-0.24, +2.76] |
| partition switch, given the corrected content | +0.92 [-0.27, +2.14] |
| partition switch, given the original content | -0.46 [-1.23, +0.36] |
| interaction | +1.37 [+0.12, +2.65] |

### Real-table content minus the mean of the 10 noise contents

| design | PB | PRMB |
| --- | --- | --- |
| SynCal W fixed | -0.03 [-1.48, +1.50] | +0.53 [+0.28, +0.79] |
| SynCal partition fixed | -0.00 [-1.30, +1.26] | +0.55 [+0.28, +0.85] |
| free refit | +0.35 [-1.01, +1.78] | +0.64 [+0.35, +0.95] |

On PRMB, 0/10 noise draws reach the real content in any design.

### PRMB, 2x2 decomposition

| term | estimate [95% CI] |
| --- | --- |
| content main effect | -0.27 [-0.45, -0.11] |
| weights main effect | +0.03 [-0.05, +0.10] |
| interaction | +0.01 [-0.10, +0.13] |

## What is established (each term isolated by an arm)

1. **No single factor carries the PB gain.** The corrected content with SynCal's exact weights gives +0.97. The
   corrected fit's weights on the original columns give +0.74. Both CIs include 0.
2. **The PB content part is not specific to the position table.** The corrected columns are worth what noise is worth:
   - with SynCal's partition fixed, +1.32 vs +1.32;
   - with SynCal's W fixed, +0.97 vs a mean of +0.99;
   - zeroing the trio's weights gives +1.10.

   So on PB the content part acts as removal of the original trio's contribution. The data cannot detect a
   content-specific benefit; the CI half-width is about 1.4 F1.
3. **The weight part needs the changed content.**
   - With corrected columns, changing one weight block of SynCal's W gives the full gain: w9 to .035 gives +2.08;
     digits to .356 gives +2.56.
   - On the original columns, the same edits give +0.07 and +0.11, and the real partition refit gives -0.46. The
     partition-by-content interaction is +1.37 [+0.12, +2.65].
   - The lever is the ratio of w9 to the digit weights. Restoring SynCal's w9 inside the real W costs nothing (+2.29);
     restoring SynCal's digits costs -0.48.
4. **Among position tables, bucket 0 is what matters.** Permutations that keep bucket 0 in place beat the real table
   when the weights or the partition are held fixed:
   - SynCal W fixed: +1.16 to +1.37, against +0.97 for the real table;
   - SynCal partition fixed: +1.58 to +1.77, against +1.32.

   Under the free refit they reach +1.39 to +1.97, against +2.24. The other 16 permutations are lower in every design.
5. **On PRMB the content does carry information.** The loss is all content, and the weights add nothing. The corrected
   columns beat noise in every design, but lose -0.31 against the original columns when the answer level is removed
   (zero table at SynCal W). The position table adds +0.01 over answer-z (at the real-fit W).

## Association only (no arm isolates it)

- **Step 0, PB.** The original trio raises step-0 scores by +0.44 relative to later steps (SynCal W). The corrected
  trio gives -0.19 and noise about 0.
  - SynCal flags step 0 first in 19.7% of opened answers; gold first errors are at step 0 in 129/1,095 = 11.8%.
  - The corrected arm cuts step-0 first flags to 12.6%. Early step-0 flags on later-error answers fall from 93 to 54,
    clean answers opened at step 0 from 83 to 47, and exact hits at gold step >= 1 rise from 301 to 328.
  - Raising the digit weights pushes step 0 down further: the digit block's step-0 contribution goes from -0.40 to -0.60.
  - So PB is consistent with rewarding the removal of a step-0 push. No step-0-only arm was run.
- **The partition switch.** Why L-SML merges column 9 for some contents and not others: the real table, the
  bucket-0-kept permutations and 3/5 zero-table noise draws do; the zero table and the other permutations do not.
  This was not investigated here.

## Caveats

- Dev only, on data that was inspected repeatedly. Most single-component CIs include 0.
- PB F1 at a matched count moves a lot under random perturbations of the score. The 10 noise contents at fixed SynCal W
  span +0.03 to +2.26 (SD 0.64), so single-arm differences of about 1 point are within that spread.
- **Correction to the brief.** On PRMB dev, 4/20 permuted tables reach the real table in the free refit
  (`part2_placebo.json`, `n_ge_real` = 4). The figure "20/20" in RED_TEAM.md is the test side.

## Files

- `factorial.py`: main run. It writes `FACTORIAL_RESULT.json` (input hashes, parity, every cell) and its stdout goes to
  `factorial.log`.
- `mechanism.py`: 2x2 and partition-design effects with CIs, the noise-null comparison, and the step-0 diagnostics. It
  writes `MECHANISM_RESULT.json`, and its stdout goes to `mechanism.log`.
- Run both with `.venv/bin/python -B <script>`, about 40 s each.

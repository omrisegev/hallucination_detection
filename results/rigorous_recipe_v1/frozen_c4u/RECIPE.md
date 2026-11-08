# Frozen recipe C4U-parisi-within-jaffe-cross-v1 (2026-11-07)

Frozen by Omri ("Freeze C4.U now", 2026-11-07), after the rule fixed before the refit bootstrap
(`refit_bootstrap/README.md`, Step 513) adopted C4.U. It replaces C10, the carry since 2026-11-04 (Step 502).
Any change to what follows gets a new recipe id. `freeze.py` refuses drift (code hashes, input hashes, outputs).

**Note 2026-11-08 (Omri approved, `c4u_external_v1/PROTOCOL.md` section 10.1): R1 on every benchmark.**
- **The change.** The recipe's representation is R1 on every benchmark, the representation stage 1 chose. Step 1's
  Socratic line (R0) recorded only that Socratic's raw channel values were not available on 2026-11-07.
- **The check.** The raw bank files arrived and passed the input gates in `c4u_external_v1/PARITY.json`:
  - their per-answer z reproduces the stored Socratic and Hard2Verify channels to 1.9e-7;
  - the R1 builder reproduces PRMBench's `build_R1` to < 1e-12.
- **What did not change.** The id, `c4u.py` and `freeze.py`. The Socratic R0 numbers in this file and in
  `FROZEN_C4U.json` stay as the record of the run on 2026-11-07.

The recipe works on one cell: one PRM × one benchmark. It costs what AUTO costs: one backbone pass plus one PRM.
Everything is fitted on the cell's own answers, without labels.

## Steps

1. **Inputs, 18 columns per step.**
   - Column 0, zp: the answer-z of the PRM risk arm.
   - Column 1: the raw PRM error probability p = 1 − reward, standardized over the benchmark.
   - Columns 2-17, 16 telemetry channels:
     - PRMBench (rep R1, stage 1): the answer-z of the global rank→normal channels.
     - Socratic (rep R0): the stored answer-z channels N16, as in every Socratic run of this line.
2. **Partition and score.** L-SML (`rr_common.lsml` = `stage8.fit`, `lsml_continuous_guarded` defaults) over the
   18 columns, anchored on column 0. It gives a step score s and a partition of the columns into groups.
3. **Votes, +1 = error.**
   - Column 0: the GAP vote.
   - Column 1: absolute, p > 0.5.
   - Every other column: the GAP vote after orienting the column by the sign of its correlation with s.
4. **C4 orientation.** Each continuous column j ≥ 1 is negated when corr(x_j, s) < 0; column 0 is never negated. Each
   column is then standardized over the cell.
5. **One score and one vote per group, same weights for both.**
   - Groups of ≥ 3 members: weights |u_i| / Σ|u|, where u is the off-diagonal rank-one fit of the covariance of the
     oriented, standardized members (Parisi 2014; `rank_one_offdiag`). The sign of u plays no role.
   - Pairs and singletons: equal weights.
   - Group score: Σ w_i x_i, standardized over the cell.
   - Group vote: +1 if Σ w_i v_i > 0, otherwise −1. A tie counts as no error.
6. **Cross-group fit (Jaffe 2015).** `spectral_binary` on the group votes, anchored on the group that holds column 0.
   The posterior is naive Bayes per step, with the prevalence clipped to [.01, .99].
7. **Ranking.** Rank = Σ_k lw_k · score_k, with lw_k = ½(logit ψ_k + logit η_k) and ψ, η clipped to [.001, .999].
8. **Count and flags.**
   - Per answer: k = round(Σ posterior over its steps), minimum 0, so an answer can get no flags.
   - Flags: the top k steps of the answer by rank.
9. **Failure.** With fewer than 3 groups, or no group holding column 0, the recipe raises `RecipeFailure`. There is
   no fallback. It never fired: there are 4-8 groups in all 8 cells and all 8,000 refit draws.

## Not part of the recipe

- The neighbor fill.
- A label-switch guard.
- The Markov / HMM steps and forward extension (stage 3).
- The global threshold (stage 4).
- C10's member flips.
- Dropping members whose sign cannot be identified. This was proposed after Step 513 and has not been tested.

## Code and parity

- **Code.**
  - `c4u.py`: the entry point `c4u(c, X, ab)` on the output of `load(bench, prm, rep)`.
  - `freeze.py`: writes the freeze once (`--write`) and checks for drift on every later run.
- **Parity, asserted on every run.**
  - Rank and flags are bitwise equal to `review_after_stage4/lit_within/run.py:method(c, X, ab, flip=False, wmode='U')`.
  - PRMScore and within-AUC equal `lit_within/RESULTS.json` and row 0 of `refit_bootstrap/RESULTS.json` to < 1e-9.
- **`FROZEN_C4U.json`** holds, per cell:
  - the sha256 of the inputs and of the labels (kept apart: labels only score);
  - groups, weights and C4 signs;
  - the flag hash (exact) and the rank hash (exact, and rounded to 1e-9);
  - PRMScore, within-AUC and prevalence.

  It also hashes the 49 repo code files the recipe and the check load, with CRLF normalized to LF. The data stay
  outside git (`COLLECTION_DATA`, the ABL5 scores, the `E.load` caches); only their hashes are recorded.

## Numbers (development data: all 8 cells were inspected repeatedly in Steps 495-513)

Official PRMScore; the 95% CIs refit the whole pipeline on each of 1,000 source-grouped draws (Step 513). The
"collapse" column is the share of draws falling more than 2 points below the full-data value.

| cell | PRMScore | within-AUC | minus C10 | minus AUTO+GAP | minus TELE16+GAP | collapse |
|---|---|---|---|---|---|---|
| PRMBench Qwen-7B | 71.44 | .8398 | −0.04 [−0.27, +0.21] | +1.57 [+1.00, +2.00] | +2.18 [+1.37, +2.59] | 0% |
| PRMBench Qwen-72B | 72.58 | .8527 | −0.48 [−0.75, +0.00] | +2.40 [+1.30, +2.79] | +2.89 [+2.32, +3.42] | 0% |
| PRMBench PURE | 69.94 | .8181 | +0.01 [−0.10, +0.18] | +0.88 [+0.48, +1.28] | +1.23 [+0.83, +1.62] | 0% |
| PRMBench RLHFlow | 67.88 | .7900 | +0.68 [−0.01, +0.99] | +1.96 [+1.11, +2.40] | +1.71 [+0.97, +2.19] | 0.2% |
| Socratic Qwen-7B | 72.07 | .8290 | −0.61 [−1.39, +3.36] | +6.59 [+1.49, +7.37] | +7.61 [+2.80, +8.23] | 18% |
| Socratic Qwen-72B | 60.43 | .6633 | +0.29 [−0.65, +0.70] | +0.02 [−0.74, +2.40] | +1.78 [+0.77, +3.08] | 0.2% |
| Socratic PURE | 66.62 | .7265 | −0.76 [−1.09, +0.01] | +3.17 [+2.50, +3.81] | +2.70 [+2.02, +3.32] | 0% |
| Socratic RLHFlow | 55.45 | .5941 | −0.42 [−1.26, +1.01] | −2.21 [−3.85, −0.80] | −2.08 [−3.65, −0.75] | 0.7% |

## Known weaknesses, frozen with the recipe

- **Development evidence only.** No untouched confirmation data have been chosen yet.
- **Not "equal to C10".** Under refit no PRMScore difference from C10 is significant, but the points include −0.48
  (PRMBench Qwen-72B) and −0.76 (Socratic PURE).
  - Within-AUC is significantly lower than C10 in 2 cells: PRMBench Qwen-7B (−.003) and Socratic PURE (−.022).
  - It is significantly higher in 2 cells: PRMBench RLHFlow (+.009) and Socratic RLHFlow (+.003).
- **The choice of the weighted vote over C4.Us rests on a tie.** On Socratic PURE C4.U is worse in 75% of draws and
  never better; the refit CI's upper bound is exactly 0.
- **Collapse on Socratic Qwen-7B in 18% of refit draws.**
  - The C4 sign of energy_innovation (correlation with s near 0) differs from the full-data sign in 42.5% of draws.
  - C4.U collapses in 42% of those draws, and in 0.3% (2 of 575) of the others.
  - AUTO and TELE16 do not collapse there.
- **Below the historical arms on Socratic RLHFlow**, below both AUTO+GAP and TELE16+GAP.
- **Below the plain PRM.** On Socratic Qwen-72B and PURE the plain PRM beat C10 by 11.8 and 3.2 points (Step 512).
  C4.U is within 0.8 of C10 there.

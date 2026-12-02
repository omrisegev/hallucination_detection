# SynCal-corrected-global-cp-v1: frozen recipe

**Decision.** On 2026-12-03 Omri answered "Yes, freeze it" to the question: freeze corrected global + change point
under a new id as the confirmation candidate.

**Source.** The recipe is the `corrected_global_change_point` arm of Step 534
(`results/ssl_corrected_global_score_v1_2026-12-01`). Step 534 declared that arm secondary and descriptive. Freezing
it changes no number. It fixes the recipe so that it can be tested once on data nobody has seen.

**Status.** A frozen development candidate, not a confirmed method. Both halves of both benchmarks were inspected
repeatedly before the freeze (see the limits below).

## The recipe

The input for each answer is the step telemetry of the 7B scoring model, from one teacher-forced pass over the
provided answer, in the STEPS format: `stats` [S, 11, 4], `step5` [S, 5], `digit_active` [S, 3], `nonempty` [S] and
`offsets`. The recipe reads no correctness field.

1. **Readout.** Each step gets 16 channels: the hard top-10 readout of the 11 token channels, then the 5 step
   channels.
   - PRMBench keeps empty steps and fills them with the answer's mean.
   - ProcessBench drops empty steps, and its prediction is mapped back to the official step index.
   - The scored data have no empty steps.
2. **Head 1 (SynCal, unchanged).** Each channel is z-scored within the answer; digit channels use only
   digit-active steps. The z-scores are multiplied by `weights1` to give the within-answer score, and GAP picks the
   candidate steps.
3. **Original global score (SynCal, unchanged).** RankGauss maps each value against the dev reference, and the
   result is multiplied by `weights2`.
   - SynCal flags a step when it is a GAP candidate and its global score is above tau.
   - tau = 1.40236 on ProcessBench and 2.03531 on PRMBench.
4. **k.** SynCal's count on the same data: the answers with at least one flag (ProcessBench), or the flagged steps
   (PRMBench).
5. **Change 1: the position-corrected trio.** The trio is `chosen_surprisal`, `realized_z` and `realized_drv`.
   - Each trio channel becomes its within-answer z minus the dev median of that z at the step's position. Positions
     9 and above share one entry.
   - The corrected global score is RankGauss against the corrected dev reference, multiplied by
     `weights_corrected`. These weights come from the L-SML fitted, without labels, on the corrected dev matrix.
6. **Change 2: SynCal's count instead of a new tau.**
   - tau_c is the midpoint between the k-th and (k+1)-th largest unit values of the corrected score. On
     ProcessBench a unit value is each answer's maximum over its GAP candidates; on PRMBench it is the score of each
     GAP candidate step.
   - A step is flagged when it is a GAP candidate and its corrected score is above tau_c.
7. **Change 3: the change point.**
   - For each answer, t* is the first split that maximizes sqrt(t(m-t)/m) x (mean after t - mean before t) of the
     corrected score.
   - When the answer already has a flag, t* comes before its earliest flag, and the corrected score at t* is above
     tau_c, t* is flagged too.
   - This rule never opens or closes an answer. It only moves the first flag earlier (and on PRMBench it adds a
     flagged step).
8. **Output.**
   - ProcessBench: the first flagged step, or "no error" when the answer has no flag.
   - PRMBench: every flagged step is predicted erroneous.

`recipe.py` implements these steps in 272 lines of numpy and scipy, with no other project code. Every function
copies the semantics of the code Step 534 ran, and the source of each function is named in the file.

## Parameters

`PARAMS_<bench>.npz` holds the parameters, and `PARAMS.json` gives a readable summary and the provenance.
`build_params.py` fitted them once on the dev half. It read no correctness field, as `audit.py` confirmed.

| per benchmark | what | fitted on |
|---|---|---|
| `tau`, `weights1`, `weights2` | SynCal's frozen threshold and head weights | the dev replay (SynCal, 2026-11-19) |
| `ref_original_0..15` | RankGauss reference of the 16 original channels | dev steps |
| `table_<trio>` | per-position median of the trio's answer-z, positions 0-9 | dev steps |
| `ref_corrected_{2,11,12}` | RankGauss reference of the corrected trio. The other 13 channels reuse the original references. | dev steps |
| `weights_corrected` | L-SML weights of the corrected global score | dev steps |

The corrected head's L-SML groups:
- **ProcessBench (K = 4).** One group is the trio itself. The others are
  {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}, the three digit channels, and
  {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}.
- **PRMBench (K = 6).** Again one group is the trio, and one is the three digit channels. The others are
  {q15_H1, logprob_margin, true_tail50}, {q15_VE1, energy_level, bocpd_p0},
  {energy_innovation, top15_turnover, top50_js} and {dominant_freq16}.
- No channel is dropped on either benchmark. The weights are listed in `PARAMS.json`.

The builder checked every parameter against Step 534:
- the readout equals the replay's raw matrix;
- the parameters reproduce SynCal's GAP and final dev flags;
- the position table equals the transferred `TABLES.json` to 1e-10;
- the corrected L-SML dev score is bitwise equal to Step 534's frozen one.

## Parity and the drift check

`freeze.py --write` applied `recipe.py` with these parameters to the dev and test halves of both benchmarks. It
checked the outputs against Step 534's frozen predictions (`FROZEN_<bench>_<side>.npz`). The record is
`FROZEN_CGCP.json`.

- **Flags.** The GAP candidates, SynCal's flags, the corrected-only flags and the candidate's flags are bitwise
  equal in all 4 cells. A second change-point arm (on SynCal's own score) is also bitwise equal.
- **Scores.** The largest difference is 2.7e-15.
- **k and tau_c.** Both equal the values in Step 534's `FREEZE.json`:

| cell | answers | k | tau_c | candidate's flagged units |
|---|---|---|---|---|
| ProcessBench dev | 1,695 | 1,143 answers | 1.54277 | 1,143 answers |
| ProcessBench test | 1,705 | 1,183 answers | 1.49495 | 1,183 answers |
| PRMBench dev | 3,499 | 5,444 steps | 2.09070 | 5,680 steps |
| PRMBench test | 3,470 | 5,718 steps | 2.03964 | 5,927 steps |

Run the drift check with `.venv/bin/python -B results/syncal_cgcp_frozen_v1_2026-12-03/freeze.py`.
- **What it checks.** It recomputes everything and exits 1 on any change to:
  - the code (`recipe.py`, `audit.py`, `freeze.py`, `build_params.py`);
  - the parameters or the input hashes;
  - the flags, the scores, k, tau_c or the flagged units.
- **When Step 534's frozen files are present,** it also re-asserts parity.
- **What it needs.** Only this folder, plus the hashed telemetry inputs:
  - `results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_<bench>_C.npz`;
  - `results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json`.
- **What it does not need.** Any of the untracked code folders that Step 534 loads.

## What does not change

Do not change any of these:
- the input format;
- the 16 channels and the readout;
- SynCal's heads, references, weights and tau;
- the trio, the position tables and the cap at 9;
- the corrected references and weights;
- the count-transfer rule, including the midpoint;
- the change-point rule.

Any change gets a new recipe id. Applying the recipe to another scoring model's telemetry needs parameters refitted
on that model's dev data, and that is also a new id.

## Numbers so far (development evidence)

Both halves had been read before, so these are development numbers.
- **Sources.** The rows against SynCal come from `results/syncal_day_review_2026-12-02/VERSIONS.json`. The rows
  against SynCal + change point come from `advisor_review/recompute_534.json` in the same folder.
- **Bootstrap.** Both files use a paired question-group bootstrap (2,000 draws, seed 20261118).
- **Share.** The share is the fraction of draws with the difference <= 0.

| | dev | test |
|---|---|---|
| ProcessBench F1, candidate vs SynCal | 47.14 vs 43.64, +3.51 [+1.55, +5.49], share 0.05% | 45.56 vs 43.34, +2.22 [+0.33, +4.21], share 1.3% |
| PRMScore, candidate vs SynCal | 68.92 vs 68.91, +0.01 [-0.23, +0.24] | 68.57 vs 68.56, +0.01 [-0.22, +0.23] |
| ProcessBench, vs SynCal + change point | +2.74 [+0.94, +4.57] | +1.43 [-0.31, +3.23] |
| PRMScore, vs SynCal + change point | -0.25 [-0.45, -0.05] | -0.12 [-0.32, +0.09] |

The day review's README, its page and HISTORY Step 538 give the dev lower bound as -0.46. The saved value is
-0.4549, which rounds to -0.45.

## Limits, stated with every number

- **The data were used before.** Test labels of these halves were read by at least 16 computations on 11 occasions
  since 2026-11-19 (count from the day review).
  - The change point was scored on the ProcessBench test half on 2026-11-30.
  - This arm is the highest of at least 35 variants scored on that half.
- **It is not standalone.** The operating point comes from SynCal's count on the same data. At its own synthetic
  calibration, the corrected score's dev gain is +0.13 [-1.55, +1.85].
- **The mechanism is not shown.** Placebo versions of the trio correction give nearly the same ProcessBench gain.
  The split into step 0 and answer choice holds on dev only.
- **PRMBench.** The candidate is slightly below SynCal + change point, and it flags more steps than SynCal (5,927 vs
  5,718 on test).
- **The change point joined before untouched data.** Step 534's protocol said the change point would enter a recipe
  only after a test on untouched data. Omri's decision of 2026-12-03 puts it in the candidate now.
  - So the untouched test decides the whole candidate, change point included.
  - Its contrast against SynCal + change point shows what the corrected score adds beyond the change point.

The next step is a single pre-declared test on data that nobody has seen. The draft protocol is
`CONFIRMATION_PROTOCOL_DRAFT.md`; it needs Omri's approval and his choice of data.

## Running it on new data

```python
import numpy as np
import recipe as F

params = F.load_params('PARAMS_processbench.npz')
with np.load('STEPS_new.npz', allow_pickle=False) as s:
    pool = F.pool('processbench', s['offsets'], s['nonempty'], s['stats'], s['step5'], s['digit_active'])
out = F.apply(pool, params)
out['prediction']   # official index of the first erroneous step per answer; -1 = no error
```

For PRMBench, use `PARAMS_prmbench.npz`. `out['corrected_global_change_point']` holds the step flags (True means the
step is predicted erroneous).

## Files

| file | role |
|---|---|
| `recipe.py` | the recipe (standalone) |
| `PARAMS_processbench.npz`, `PARAMS_prmbench.npz` | frozen parameters |
| `PARAMS.json` | readable parameters, checks, input and code hashes, and the label audit of the build |
| `build_params.py` | one-time builder; uses Step 534's code to fit the L-SML weights |
| `freeze.py` | parity at freeze time; drift check afterwards |
| `FROZEN_CGCP.json` | the freeze record: hashes, parity margins, outputs per cell, and the label audit |
| `audit.py` | records every file opened and npz key read; the scripts assert that no correctness field was read |
| `CONFIRMATION_PROTOCOL_DRAFT.md` | the proposed confirmation test (not approved) |

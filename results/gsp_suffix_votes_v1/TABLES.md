# C4.U with first-flag votes on ProcessBench (2026-11-09)

Development evidence; ProcessBench, 4 PRMs, one PRM per cell. Design: `run.py` docstring (fixed before the run).
Readout: first step with posterior > .5. F1 = harmonic mean of accuracy on erroneous and correct answers, mean of 4 subsets.

## Reading

**None of the three variants works.** All three are far below the PRM alone (72.9 / 78.2 / 52.6 / 29.2) and below
frozen GSP with the PRM's gate and count (69.7 / 75.6 / 42.6 / 29.8).

- **SUFFIX** (from the first GAP flag to the end).
  - **F1:** 0.0 in all 4 PRMs.
  - **No "no error":** as expected, every column except the PRM-probability column flags the last step of every
    answer. The posterior there is always above .5.
  - **Location is not better either.** On erroneous answers the prediction is exact in 41 / 57 / 37 / 29%, against
    the PRM's 60 / 69 / 36 / 15%.
  - **Prevalence:** the latent label "an error has already occurred" is estimated at .66-.76.
- **FIRST** (only the first GAP flag).
  - **F1:** 7.7 / 24.7 / 19.9 / 1.2.
  - **Why:** each column flags exactly one step per answer, and different columns flag different steps. The group
    votes rarely agree, so the posterior seldom passes .5.
  - **Where it lands:** when it does pass, it is mostly too early (56% early on Qwen-7B).
- **SUFFIX+FLOOR** (adds the absolute floor of Step 522).
  - **F1:** 42.7 / 39.0 / 13.6 / 10.9.
  - **"No error":** only 3-14% of answers, against 34.7% true.
  - **Location:** exact in 47 / 55 / 41 / 29%.

**What this shows.** Changing the shape of GAP's votes does not give GSP a first-crossing location or a "no error"
decision. Both come from a per-step score on an absolute, calibrated scale, and GAP's votes are relative to the answer
whatever shape they take.

## Average F1 (error-answer acc / correct-answer acc)

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| SUFFIX | 0.0 (44 / 0) | 0.0 (58 / 0) | 0.0 (38 / 0) | 0.0 (31 / 0) |
| FIRST | 7.7 (31 / 5) | 24.7 (49 / 17) | 19.9 (19 / 23) | 1.2 (16 / 1) |
| SUFFIX+FLOOR | 42.7 (49 / 38) | 39.0 (57 / 30) | 13.6 (43 / 8) | 10.9 (29 / 8) |
| PRM native | 72.9 (62 / 89) | 78.2 (71 / 87) | 52.6 (39 / 84) | 29.2 (19 / 64) |
| GSP, PRM gate + count (Step 521) | 69.7 (57 / 89) | 75.6 (67 / 87) | 42.6 (29 / 84) | 29.8 (20 / 64) |

## Where the prediction lands on erroneous answers (% early / exact / late / said "no error")

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| SUFFIX | 31 / 41 / 28 / 0 | 15 / 57 / 29 / 0 | 48 / 37 / 15 / 0 | 48 / 29 / 22 / 0 |
| FIRST | 56 / 30 / 7 / 7 | 15 / 48 / 17 / 20 | 46 / 17 / 2 / 35 | 80 / 14 / 3 / 3 |
| SUFFIX+FLOOR | 18 / 47 / 34 / 2 | 13 / 55 / 30 / 1 | 29 / 41 / 30 / 1 | 34 / 29 / 35 / 2 |
| PRM native | 12 / 60 / 15 / 14 | 18 / 69 / 7 / 5 | 5 / 36 / 30 / 29 | 57 / 15 / 6 / 22 |
| GSP, PRM gate + count (Step 521) | 12 / 55 / 19 / 14 | 18 / 65 / 11 / 5 | 32 / 28 / 12 / 29 | 56 / 16 / 6 / 22 |

## Share of answers predicted "no error" (true: 34.7%) and estimated prevalence of the latent label

| arm | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| SUFFIX | 0.0% (prev 0.666) | 0.0% (prev 0.664) | 0.0% (prev 0.758) | 0.0% (prev 0.761) |
| FIRST | 6.2% (prev 0.191) | 18.7% (prev 0.160) | 31.0% (prev 0.115) | 2.1% (prev 0.164) |
| SUFFIX+FLOOR | 14.3% (prev 0.546) | 11.0% (prev 0.575) | 3.2% (prev 0.641) | 3.7% (prev 0.674) |

## Paired bootstrap, average F1 (1,000 draws, question-clustered, subset-stratified)

| PRM | contrast | delta | 95% CI |
|---|---|---|---|
| Qwen-7B | SUFFIX - PRM native | -72.9 | [-74.5, -71.2] |
| Qwen-7B | FIRST - PRM native | -65.3 | [-67.8, -63.0] |
| Qwen-7B | SUFFIX+FLOOR - PRM native | -30.3 | [-32.7, -28.1] |
| Qwen-7B | SUFFIX - GSP, PRM gate + count (Step 521) | -69.7 | [-71.3, -67.9] |
| Qwen-7B | FIRST - GSP, PRM gate + count (Step 521) | -62.0 | [-64.6, -59.6] |
| Qwen-7B | SUFFIX+FLOOR - GSP, PRM gate + count (Step 521) | -27.0 | [-29.3, -24.7] |
| Qwen-72B | SUFFIX - PRM native | -78.2 | [-79.7, -76.7] |
| Qwen-72B | FIRST - PRM native | -53.5 | [-56.2, -51.1] |
| Qwen-72B | SUFFIX+FLOOR - PRM native | -39.2 | [-41.9, -36.6] |
| Qwen-72B | SUFFIX - GSP, PRM gate + count (Step 521) | -75.6 | [-77.2, -74.1] |
| Qwen-72B | FIRST - GSP, PRM gate + count (Step 521) | -51.0 | [-53.7, -48.5] |
| Qwen-72B | SUFFIX+FLOOR - GSP, PRM gate + count (Step 521) | -36.6 | [-39.4, -33.9] |
| PURE | SUFFIX - PRM native | -52.6 | [-54.5, -50.4] |
| PURE | FIRST - PRM native | -32.6 | [-35.1, -30.0] |
| PURE | SUFFIX+FLOOR - PRM native | -39.0 | [-42.0, -36.3] |
| PURE | SUFFIX - GSP, PRM gate + count (Step 521) | -42.6 | [-45.1, -40.2] |
| PURE | FIRST - GSP, PRM gate + count (Step 521) | -22.7 | [-25.4, -20.0] |
| PURE | SUFFIX+FLOOR - GSP, PRM gate + count (Step 521) | -29.0 | [-32.3, -26.0] |
| RLHFlow | SUFFIX - PRM native | -29.2 | [-31.4, -26.6] |
| RLHFlow | FIRST - PRM native | -28.0 | [-30.5, -25.5] |
| RLHFlow | SUFFIX+FLOOR - PRM native | -18.2 | [-21.2, -15.2] |
| RLHFlow | SUFFIX - GSP, PRM gate + count (Step 521) | -29.8 | [-32.2, -27.5] |
| RLHFlow | FIRST - GSP, PRM gate + count (Step 521) | -28.7 | [-31.3, -26.3] |
| RLHFlow | SUFFIX+FLOOR - GSP, PRM gate + count (Step 521) | -18.9 | [-21.9, -15.9] |

# PRM-anchored calibrated step probability on ProcessBench (2026-11-09)

Development evidence; ProcessBench, 4 PRMs. Design: `run.py` docstring, fixed before the run. A new fusion, not C4.U.

## Reading

**The first label-free fusion that says "no error" at about the right rate on ProcessBench.** With un-normalized
telemetry it predicts "no error" for 37.8 / 32.8 / 43.9% of answers (true 34.7%), except on RLHFlow (5.0%).

**Against the PRM alone it is mixed.**

| | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| F1, un-normalized telemetry | 69.2 | 76.1 | 54.9 | 12.1 |
| F1, PRM alone | 72.9 | 78.2 | 52.6 | 29.2 |
| difference | −3.7 [−5.1, −2.4] | −2.1 [−3.1, −1.1] | **+2.3 [+0.2, +4.6]** | −17.0 |

- **PURE:** above the PRM, with a CI that excludes 0.
- **Qwen-7B and Qwen-72B:** below the PRM, with CIs that exclude 0.
- **RLHFlow:** far below. The PRM there is weak (its own F1 is 29.2), so the anchor is weak. The fused score crosses
  .5 too early in 85% of erroneous answers.

**Omri's normalization hypothesis holds inside this fusion.** Un-normalized telemetry beats per-answer-normalized
telemetry in all 4 PRMs: +0.8 / +0.8 (n.s.) / +6.6 / +6.7, the last two significant. With per-answer z the
"no error" share falls to 23-30% (Qwen and PURE) and to 2.6% on RLHFlow.

**A possible cause of the Qwen losses (not tested).** The telemetry log-odds term has a spread of about 3.6 logit
units on the Qwen PRMs. That is large next to the PRM's own evidence: the mixture lets the telemetry override
confident PRM decisions. Correct-answer accuracy drops from 89 to 85% on Qwen-7B and from 87 to 85% on Qwen-72B.

**Status.** This is a new fusion, not C4.U. It is development evidence, and adopting it would need its own recipe id.

## Average F1 (error-answer acc / correct-answer acc)

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | 69.2 (58 / 85) | 76.1 (69 / 85) | 54.9 (42 / 81) | 12.1 (14 / 11) |
| ANSWERZ | 68.4 (62 / 76) | 75.3 (72 / 79) | 48.3 (46 / 51) | 5.4 (13 / 4) |
| PRM native | 72.9 (62 / 89) | 78.2 (71 / 87) | 52.6 (39 / 84) | 29.2 (19 / 64) |

## Landing on erroneous answers (% early / exact / late / said "no error")

| rule | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | 14 / 55 / 18 / 13 | 19 / 67 / 8 / 6 | 13 / 39 / 24 / 24 | 85 / 12 / 0 / 2 |
| ANSWERZ | 11 / 60 / 23 / 6 | 16 / 70 / 10 / 3 | 9 / 43 / 40 / 9 | 85 / 12 / 0 / 2 |
| PRM native | 12 / 60 / 15 / 14 | 18 / 69 / 7 / 5 | 5 / 36 / 30 / 29 | 57 / 15 / 6 / 22 |

## Fit (share "no error", true 34.7%; mean q vs mean PRM p; spread of the telemetry log-odds; EM iterations)

| arm | Qwen-7B | Qwen-72B | PURE | RLHFlow |
|---|---|---|---|---|
| GLOBAL | 37.8%; q 0.241 vs p 0.197; sd 3.66; 47 | 32.8%; q 0.297 vs p 0.256; sd 3.54; 32 | 43.9%; q 0.211 vs p 0.220; sd 3.61; 73 | 5.0%; q 0.217 vs p 0.248; sd 5.59; 158 |
| ANSWERZ | 30.4%; q 0.215 vs p 0.197; sd 1.82; 31 | 28.9%; q 0.263 vs p 0.256; sd 1.70; 17 | 23.4%; q 0.228 vs p 0.220; sd 1.84; 42 | 2.6%; q 0.134 vs p 0.248; sd 10.75; 23 |

## Paired bootstrap, average F1 (1,000 draws, question-clustered, subset-stratified)

| PRM | contrast | delta | 95% CI |
|---|---|---|---|
| Qwen-7B | GLOBAL - PRM native | -3.7 | [-5.1, -2.4] |
| Qwen-7B | ANSWERZ - PRM native | -4.5 | [-6.0, -3.0] |
| Qwen-7B | GLOBAL - ANSWERZ | +0.8 | [-0.7, +2.3] |
| Qwen-72B | GLOBAL - PRM native | -2.1 | [-3.1, -1.1] |
| Qwen-72B | ANSWERZ - PRM native | -2.9 | [-4.1, -1.7] |
| Qwen-72B | GLOBAL - ANSWERZ | +0.8 | [-0.5, +1.9] |
| PURE | GLOBAL - PRM native | +2.3 | [+0.2, +4.6] |
| PURE | ANSWERZ - PRM native | -4.3 | [-6.5, -2.1] |
| PURE | GLOBAL - ANSWERZ | +6.6 | [+4.4, +8.8] |
| RLHFlow | GLOBAL - PRM native | -17.0 | [-19.7, -14.4] |
| RLHFlow | ANSWERZ - PRM native | -23.7 | [-26.5, -21.1] |
| RLHFlow | GLOBAL - ANSWERZ | +6.7 | [+5.0, +8.4] |

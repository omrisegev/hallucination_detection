# Rule C on the ProcessBench test side: result (2026-11-19)

**The frozen rule passed its pre-declared test.** On the untouched PB test side (1,705 answers, 1,419 question groups),
rule C reaches F1 43.34. The label-free reference reaches 38.98. The difference is +4.36, 95% CI [+1.72, +6.88], and
success was defined as a lower bound above 0.

## The rule (frozen in `PROTOCOL.md`, hashes in `FREEZE_HASHES.txt`)

- GAP chooses the locations, as before.
- A GAP flag is kept only if the step's global score sg is above tau = 1.40236.
- An answer with no flag left is predicted error-free.
- tau was chosen on dev from a synthetic pseudo-benchmark: prefixes of real answers, paired with the same prefixes
  where step k is corrupted (`dev_rule_agentS2/`).
- No estimate of the error rate is used.

## Test results (`out/PHASE2_TEST_RESULT.json`)

| arm | F1 [95% CI] | SLA | accuracy on erroneous answers | accuracy on clean answers | 0-flag share |
|---|---|---|---|---|---|
| **rule C** | **43.34 [40.21, 45.87]** | 34.49 | 34.49 | 58.64 | .31 |
| label-free reference: answer-score gate at pi-hat .586 | 38.98 [35.37, 42.15] | 26.66 | 26.66 | 73.62 | .41 |
| no gate | 0 | 38.21 | 38.21 | 0 | 0 |
| context (uses labels): answer-score gate at the true pi .66 | 41.06 [37.56, 44.00] | 30.27 | 30.27 | 64.62 | .34 |

Paired differences for C:

| comparison | full test | half A (853) | half B (852) |
|---|---|---|---|
| vs the label-free reference (primary) | +4.36 [+1.72, +6.88] | +3.64 [+0.19, +7.10] | +5.97 [+1.70, +10.24] |
| vs the true-pi gate (context) | +2.28 [+0.27, +4.26] | +1.80 [−1.00, +4.44] | +3.70 [+0.21, +7.08] |

## Notes

- **It replicates the dev result.** Dev: 43.64, +2.66 vs the same reference. Test: 43.34, +4.36.
- **The gain comes from the erroneous side.** Accuracy on erroneous answers rises from 26.7 to 34.5, while accuracy on
  clean answers falls from 73.6 to 58.6. The step filter closes fewer answers, but more accurately.
- **The rule also beats the gate that knows the true error rate**, on the full test side and on half B. On half A the
  CI includes 0.
- **Only tau is transferred from dev.** The test side has no synthetic children, so tau was not re-selected on test.
  Using the method on a new dataset needs synthetic corruptions of that dataset and one teacher-forced pass over them.
- **Selection:** rule C was the best of 15 dev rules (5 agents × 3 variants). This test is the protection against
  that selection, and it was run once.
- **PRMBench:** tested afterwards in a separate frozen run; see the section below.

# Rule C on the PRMBench test side (2026-11-19, `PROTOCOL_PRMBENCH.md`)

**The rule passed, but only by the narrowest margin.** On the PRMBench test side (3,470 answers, 353 question
groups), rule C reaches PRMScore 68.56, against 68.17 with no gate. The difference is +0.39, 95% CI [+0.0004, +0.79].
- Exactly 2.5% of the bootstrap draws are at or below 0, so the lower bound passes the pre-declared criterion
  (above 0) by a hair.
- This test side was already scored once in earlier work, for other methods. The confirmation is weaker than on
  ProcessBench.

Results (`out/PRMB_PHASE2_TEST_RESULT.json`):

| arm | PRMScore [95% CI] | TPR on erroneous steps | FPR on erroneous steps | flag rate | 0-flag share |
|---|---|---|---|---|---|
| **rule C** | **68.56 [67.61, 69.46]** | 42.1 | 7.6 | 12.3 | .18 |
| no gate | 68.17 [67.32, 69.01] | 50.0 | 11.9 | 18.1 | 0 |
| answer-score gate at pi-hat .696 | 65.62 | 39.0 | 9.3 | 13.5 | .30 |
| context (uses labels): gate at the true pi .867 | 67.75 | 46.7 | 10.8 | 16.0 | .13 |

Paired differences for C:

| comparison | full test | half A (1,705) | half B (1,765) |
|---|---|---|---|
| vs no gate (primary) | +0.39 [+0.0004, +0.79] | +0.66 [+0.09, +1.28] | +0.14 [−0.39, +0.69] |
| vs the pi-hat gate | +2.94 [+2.36, +3.50] | +2.45 [+1.77, +3.23] | +3.43 [+2.65, +4.31] |
| vs the true-pi gate (context) | +0.81 [+0.43, +1.19] | +0.91 [+0.42, +1.48] | +0.72 [+0.21, +1.26] |

- **It replicates dev:** +0.58 there, +0.39 here.
- **The gain comes from fewer false flags:** the false-flag rate on correct steps drops from 11.9 to 7.6. The price
  is a lower detection rate of erroneous steps (50.0 to 42.1).
- **Robust against the gates:** the rule beats both the label-free gate and the gate that knows the true pi, on both
  halves. Against no gate the gain is small, and on half B it is not separable from 0.

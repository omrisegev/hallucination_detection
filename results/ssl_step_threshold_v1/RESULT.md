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
- **PRMBench was not tested here.** On dev the rule gave +0.58 [+0.13, +1.03] over no gate. The PRMBench test side
  was already scored once in earlier work, so a test there would be weaker confirmation.

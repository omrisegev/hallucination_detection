# Recalibration does not establish a joint evaluation gain

**Hypothesis.** Refitting SynCal on position-corrected inputs and choosing a new synthetic cutoff improves ProcessBench first-error F1 while preserving PRMBench quality.

**Population.** The official development sets contain 1,695 ProcessBench and 3,499 PRMBench answers. The primary evaluation uses 343 and 716 answers from separate threshold-calibration question groups, respectively. Both heads fit the unlabeled real dev pool. See `PROTOCOL.md` and `FREEZE.json`.

| Arm | ProcessBench evaluation F1 | PRMBench evaluation PRMScore |
| --- | ---: | ---: |
| Historical SynCal | 41.26 | 71.00 |
| Original features, matched recalibration | 40.66 | 69.40 |
| Step position | 39.37 | 71.08 |
| Step and token position | 40.74 | 70.39 |

**Primary contrast.** The combined arm gained +0.09 F1 [−4.81, +4.74] and +0.99 PRMScore [+0.22, +1.75] over the matched recalibration control. Step correction alone gave −1.29 F1 [−7.03, +4.17] and +1.68 PRMScore [+0.83, +2.54]. Source `RESULT.json`.

**Mechanisms visible in the result.** The combined arm found 81 exact first errors versus 72 in the matched control, and correctly cleared 63 clean answers versus 79. PRMBench gains over the matched control coexist with a lower point estimate for the combined arm than frozen SynCal. On full dev, the combined arm reaches 44.67 F1 versus 43.36 for the matched control. That retrospective contrast also uses every dev synthetic pair for threshold calibration and has a paired interval spanning zero (+1.31 [−0.53, +3.19]).

**Verdict.** The experiment leaves the ProcessBench improvement unresolved. It establishes a PRMBench gain against the matched recalibration control on this dev evaluation split. Both benchmarks and their distinct comparators should stay in the report.

**Reopening condition.** An untouched question set with an independently specified calibration procedure can test whether the ProcessBench point gain from full dev transfers.

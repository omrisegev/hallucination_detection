# Independent checks of the recalibration

| Claim | Verdict | Evidence |
| --- | --- | --- |
| All four variants' official metrics reproduce on the recorded evaluation groups and full dev sets. | Confirmed | A independently recomputed them from sealed flags and raw dev labels: ProcessBench 343/343 evaluation and 1,695/1,695 full; PRMBench 716/716 evaluation and 3,499/3,499 full. B checked masks, source identities and all sealed input hashes. C independently reproduced the evaluation metrics. |
| Recalibrated thresholds use the registered V3/V4 pairs without threshold-fit versus evaluation question overlap. | Confirmed | B independently reconstructed the question split and confirmed the archive roster. Calibration used 439 PB pairs and 1,433 PRMB pairs and no evaluation parent or V4 donor overlaps. C recomputed all 101 threshold objectives for every calibrated arm and panel, plus the historical calibration. |
| Span expansion preserves the calibration inputs. | Confirmed | C rebuilt the prefix columns from direct span slices. The reconstructed pseudo scores and GAP flags matched the saved arrays, with deterministic descending Top10 summation. Three original and three corrupted PRMBench prefixes had overlap in the full synthetic pool. None were in the primary calibration subset. |
| The joint correction improves both benchmarks on evaluation groups. | Unsupported | The ProcessBench effect versus the matched recalibration control is +0.09 F1 [−4.81, +4.74]. The PRMBench effect is +0.99 PRMScore [+0.22, +1.75]. The historical frozen reference and the all-pair retrospective panel have different calibration access. |

## Interpretation

The primary evaluation groups were held apart for threshold selection. Their unlabeled real features participate in fitting the position tables, rank transform and heads. The full-dev panel also uses all the dev synthetic pairs for threshold selection. The frozen historical reference used its original full-pair calibration. The token-versus-step contrast bundles token position subtraction and removal of the old step-zero replacement in `realized_z`.

The checks used the main `.venv/bin/python -B`. The matched question-group bootstrap remains the reported uncertainty. In a separate descriptive check, C shuffled ProcessBench onset labels within domain and length on the evaluation slice with the clean/error composition fixed. The middle 95% for the F1 change versus the matched control was [−0.91, +3.59] for the combined correction. This shuffle retains arm-specific clean accuracy and ignores group dependence, so its null need not center at zero.

Population counts, outputs and inputs are sealed in [FREEZE.json](FREEZE.json). The official metrics and bootstrap intervals are in [RESULT.json](RESULT.json).

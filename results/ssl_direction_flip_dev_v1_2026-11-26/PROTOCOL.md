# Two step-feature direction flips: development-only diagnostic

Authorized: flip energy_innovation and top50_js with fixed weights, then refit L-SML with those directions.

Intervention: negate the two already-extracted step columns. Their token readout remains frozen. This is NOT the
different intervention of changing token-level FEATURE_RISK_SIGNS before selecting the top-10 tokens.

Arms on both complete development populations:
- Baseline: exported original two heads, original GAP and original tau.
- Fixed weights: negate the two normalized step-input columns of both heads; retain both weight vectors and final
  risk orientations exactly. Verify equivalence to negating raw step columns before the appropriate normalization.
- Refit: same flipped input columns, fit both L-SML maps with the pinned original code, including its existing
  label-free orientation/group selection. Orient head 2 by correlation with head 1, as in the original recipe.

All arms: retain the half-capped GAP and strict global score > tau. Tau stays 1.4023637527655426 on ProcessBench and
2.035306788637433 on PRMBench. No calibration, feature removal, hyperparameter search, or held-out evaluation.
Refitting uses only feature matrices, not labels. The choice of the two flipped features was label-informed.

Endpoints: official ProcessBench mean of four subset F1s, PRMBench pooled macro-F1 x100 excluding original controls;
secondary exact-error/clean accuracies, PRMB error recall/false alarms, changed decisions, coefficients and score
equivalence. Paired question-group bootstrap: 2000 draws, seed 20261118, conditional on fitted maps.

Before interpreting variants: reproduce original flags and metrics, and reproduce the original maps by a fresh fit.
Stop on any failed parity assertion. Preserve original files and shared dictionary byte-for-byte. Save inputs/code
hashes, per-arm scores/flags, result JSON, and a standalone plot in this new directory.

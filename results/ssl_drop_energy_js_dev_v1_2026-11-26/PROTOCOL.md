# Remove energy_innovation and top50_js: development diagnostic

Authorized: user requested removal of these two channels, F1/PRMScore, comparison
with simple averaging, and AUC-versus-weight plots for both heads and benchmarks.

Branch: claude/ssl-step-threshold-2026-11-19. New recipe ID:
ssl-drop-energy-js-dev-v1-2026-11-26. Original frozen recipe remains unchanged.

Assumption: the two channels' positive coefficients despite reversed dev AUC may
harm fusion. Removing them may improve real dev metrics. This is label-informed
feature selection, not an independently validated label-free feature selector.

Methods: original 16-feature L-SML and equal mean controls, and 14-feature L-SML
and equal mean controls. Normalize every retained channel exactly as before:
head 1 within-answer z, digit applicability preserved; head 2 real-dev-fitted
RankGauss. Refit L-SML groups and weights on real dev inputs only. Equal fusion
is the arithmetic mean of the same normalized columns in each head. Orient
head 2 by correlation with head 1, as in the original recipe.

For each method, rebuild prefix scores using the SAME V3/V4 pairs and prefix
realized_z restandardization; apply weights learned on real dev. Select beta
from 0:.01:1 using the synthetic official endpoint, ties to largest beta;
tau is the (1-beta) quantile of head-2 scores at head-1 GAP candidates in
pseudo-clean prefixes. Keep GAP flags with score2 > tau. No real labels in
fitting or threshold calibration. Evaluate only original dev answers; no test
data, extra model inference, new variants, or GPU work.

Checks: exact original score/weight/GAP replay; exact baseline synthetic
pair ordering and original pseudo scores/flags; original beta/tau/final-flag
parity; finite arrays and full population; unchanged source hashes. Use the
archived fusion implementation, not the dirty working-tree implementation.

Report official macro-subset PB F1 and pooled PRMBench PRMScore, paired
question-group bootstrap differences (2,000 draws, fixed fitted parameters),
calibration beta/tau, full coefficients, four AUC-vs-coefficient panels,
and L-SML advantage over matched equal means for both feature banks.
Plot AUC uses the prior diagnostic: first error vs preceding correct steps,
averaged over eligible dev answers. Retained feature AUCs do not change.

Success is an improvement on both real dev endpoints and an advantage over
matched equal fusion; regression or intervals spanning zero limit the claim.

Subject: LLM Hallucinations - prm boosting: supervised weighting (Bracha's question) + estimating the error count

Hi all,

Two updates: (1) the experiment Bracha suggested, learning the fusion weights with labels instead of L-SML, and (2) where the label-free method has gone since my Oct 22 mail: it now also estimates how many steps to flag in each answer.
All numbers are PRMBench official PRMScore unless stated, one PRM per cell, development data. Figures attached (no confidence intervals on the bars; I have them if needed).

1. Supervised weights instead of L-SML (Bracha's question)

Data. The PRMs' own training data is not public in usable form (Qwen's is not released), so I used PRM800K, the closest public set with human step-level error labels (it is also what PRISM retrains on). I took the 8,000 PRM800K answers used by CROP and removed every problem that also appears in a test set (823 problems, 2,559 answers; 436 of them shared with PRMBench).

Training. One logistic regression per PRM, on exactly the same 17 inputs as our label-free fusion (AUTO): the PRM's step score plus the 16 backbone telemetry channels. L2 penalty, balanced class weights, regularization chosen by 5-fold cross-validation grouped by problem. The trained weights are then applied unchanged to PRMBench and Socratic-PRMBench, with the same GAP flag rule as every other column, so only the weighting differs.

Results (Figures 1 and 2):

PRM	PRM alone (GAP)	TELE16 (telemetry only, label-free)	AUTO (PRM + telemetry, L-SML)	LR on PRM800K
Qwen-7B	68.01	68.26	69.87	67.13
Qwen-72B	69.49	67.80	70.18	68.00
PURE	66.24	67.63	69.06	64.89
RLHFlow	59.39	68.20	65.92	56.35

On PRMBench the supervised weights lose to label-free AUTO on all 4 PRMs (by 2.2 to 9.6 points) and are even below the PRM alone; within-answer AUC drops the same way (e.g. Qwen-7B 0.791 vs 0.824).
On Socratic-PRMBench, where our telemetry is weaker, the LR is better than AUTO for the three strong PRMs (Qwen-7B 71.1 vs 65.5, Qwen-72B 67.4 vs 60.4, PURE 66.4 vs 63.5), but it still beats the PRM alone only on Qwen-7B (+1.0).
The labels do not give the strong PRM more weight: the PRM's share of the LR coefficients is 4.6% (Qwen-7B), 3.1% (Qwen-72B), 29.8% (PURE), 0.4% (RLHFlow).
So the problem of under-weighting a strong PRM out of domain is a distribution-shift problem, not only a consequence of being label-free: weights learned on one benchmark do not transfer either.

Follow-up with in-domain labels (Figure 3). I also gave the LR labels from PRMBench itself (random 50/50 splits by source problem, 20 repetitions, scored on the held-out half). About 50 labelled answers are enough for the LR to pass AUTO on 3 of 4 PRMs (100 for PURE); with all ~3,100 labelled answers it gains +1.3 to +2.6 points (Qwen-7B 71.4 vs 69.9, Qwen-72B 72.3 vs 70.2, PURE 70.4 vs 69.1, RLHFlow 68.4 vs 65.9). Below about 20 labels AUTO is better. On Socratic the same procedure also helps, but most of that gain is step position (an LR on just [PRM score, step position] matches it), which is a property of how that benchmark was built.

2. From fusion to a full label-free decision: estimating the error count (C4.U)

In the Oct 22 mail the fusion gave a ranking of the steps, and the number of steps to flag came from a heuristic (Q80, then GAP, which always flags at least one step). The new recipe, C4.U, derives both the ranking and the count from the unsupervised-ensemble theory we build on:

a. Groups. L-SML (Jaffe et al., 2016) partitions the 18 signals (two versions of the PRM score + 16 telemetry channels) into groups of dependent signals, so that signals from different groups are approximately conditionally independent given the true step label.
b. Weights inside a group. For conditionally independent signals the off-diagonal of the covariance matrix is rank one, and its leading vector is proportional to each signal's balanced accuracy (Parisi et al., 2014). We use those magnitudes as within-group weights, giving one continuous score and one binary vote per group.
c. Accuracies and prevalence without labels. On the group votes we apply the spectral estimator of Jaffe, Nadler and Kluger (2015), which recovers each group's sensitivity and specificity and the overall error prevalence from the votes alone.
d. Ranking and count. These estimates give each step a posterior probability of being an error. The ranking is the log-likelihood-ratio weighted sum of the group scores; the number of flagged steps in an answer is k = round(sum of its steps' posteriors), which can be 0 (an answer can be declared clean). The k top-ranked steps are flagged.

Everything is fitted on one PRM x one benchmark, without labels, at the same cost as before (one backbone pass + the PRM). I compare it to what I sent on Oct 22 under both Q80 and GAP, and to a reference that uses the labels: the same ranking with the true number of erroneous steps per answer (not a method; it shows how much is left in the count).

Results (Figures 4 and 5), PRMBench:

PRM	PRM native	PRM GAP	Oct 22 fusion, Q80	Oct 22 fusion, GAP	AUTO, GAP	C4.U	C4.U ranking + true count (labels)
Qwen-7B	65.49	68.01	68.25	70.40	69.87	71.44	75.86
Qwen-72B	68.18	69.49	68.90	71.09	70.18	72.58	77.73
PURE	65.31	66.24	67.29	69.51	69.06	69.94	73.99
RLHFlow	54.43	59.39	63.92	66.25	65.92	67.88	72.00

C4.U is above the Oct 22 fusion on all 4 PRMs (+0.4 to +1.6 over GAP, +2.6 to +4.0 over Q80) and above AUTO with GAP (+0.9 to +2.4; in a bootstrap that refits the whole pipeline, all 4 intervals exclude 0). Against the PRM alone it adds +3.1 to +8.5 over GAP and +4.4 to +13.5 over the PRM's native threshold.
Telemetry only (TELE16, label-free): C4.U is above it on 3 of 4 PRMs (+2.3 to +4.8) and slightly below on RLHFlow (67.88 vs 68.20).
Within-answer AUC (ranking quality): C4.U 0.840 / 0.853 / 0.818 / 0.790, against AUTO 0.824 / 0.828 / 0.799 / 0.765 and the PRM alone 0.801 / 0.795 / 0.763 / 0.662.
Where the gain comes from: with the same C4.U ranking, its own count adds only +0.1 to +0.5 over GAP; most of the gain over AUTO is the better ranking. The count itself still over-flags (2.1 to 2.5 steps per answer, against 1.9 true errors per answer), and with the true count the same ranking would reach 72.0 to 77.7, about 4 to 5 more points. So estimating the per-answer count is now the larger open lever, and the theory gives us a principled place to improve it (the posterior).

Limits, to be clear: these are development results on data we have inspected many times; confirmation on untouched data is still to be chosen. On Socratic-PRMBench C4.U beats the PRM alone on Qwen-7B (72.1 vs 70.1) and RLHFlow (55.5 vs 50.4), but stays below it on Qwen-72B (60.4 vs 71.7) and PURE (66.6 vs 70.6), the same strong-PRM weighting problem as before, and it is unstable on Socratic Qwen-7B (it collapses in about 18% of bootstrap refits).

Next: run C4.U through the PRISM and CROP protocols (and Hard2Verify) for the comparison table, and work on the count estimate.

References
- Parisi, Strino, Nadler, Kluger. Ranking and combining multiple predictors without labeled data. PNAS 2014. https://www.pnas.org/doi/10.1073/pnas.1219097111
- Jaffe, Nadler, Kluger. Estimating the accuracies of multiple classifiers without labeled data. AISTATS 2015. https://proceedings.mlr.press/v38/jaffe15.html
- Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised ensemble learning with dependent classifiers. AISTATS 2016. https://proceedings.mlr.press/v51/jaffe16.html
- Lightman et al. Let's verify step by step (PRM800K). ICLR 2024. https://arxiv.org/abs/2305.20050
- PRMBench: Song et al., 2025. https://arxiv.org/abs/2501.03124

Figures
1. Supervised (PRM800K) vs label-free weighting, PRMScore, PRMBench and Socratic-PRMBench
2. Same, within-answer AUC
3. In-domain labels on PRMBench: AUTO vs LR with 50 / all labelled answers
4. PRMBench PRMScore: C4.U vs the Oct 22 columns (Q80, GAP) and the true-count reference
5. PRMBench within-answer AUC of each ranking

Omri

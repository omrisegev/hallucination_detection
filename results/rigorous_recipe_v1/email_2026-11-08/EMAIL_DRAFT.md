Subject: LLM Hallucinations - prm boosting: supervised weights + GSP

Hi Ofir, Bracha and Amir,

Bracha, first of all - how is the little one doing? I hope the fever is long gone, that everything is fine now, and that you got some rest after a hard week. Wishing you all good health.

As promised after your question on Oct 29, I tried using labelled error-detection data to find the weights instead of finding them without labels. Below are the results, together with a new version of the label-free method, which I now call GSP (Grouped Spectral Posterior).

TL;DR:

Supervised weights do not solve the strong-PRM problem. An LR trained on PRM800K labels loses to our label-free fusion on PRMBench on all 4 PRMs, and does not give the strong PRMs more weight. Labels from PRMBench itself do help: about 50 labelled answers are enough to pass it.

GSP replaces the plain L-SML score with an estimator from Nadler's line of work, and gives both the ranking of the steps and how many of them to flag in each answer, without labels. On PRMBench it reaches 71.4 / 72.6 / 69.9 / 67.9 PRMScore (Qwen-7B / Qwen-72B / PURE / RLHFlow), above the PRM + telemetry fusion I sent on Oct 22 on all 4 PRMs (+0.4 to +1.6).

The honest version is that the count, which was the motivation, adds the least so far (+0.1 to +0.5). Most of the gain is better ranking. With the true number of errors per answer, the same ranking would get 4 to 5 more points, so that is the next lever.

1. Supervised weights instead of L-SML (Bracha's question)
The PRMs' own training data is not public (Qwen's is not released), so I used PRM800K [1], the closest public set with human step labels and also what PRISM retrains on. I took CROP's 8,000 answers and removed every problem that also appears in a test set (823 problems, 436 of them shared with PRMBench). Then one logistic regression per PRM, on exactly AUTO's inputs (the PRM score + 16 backbone telemetry channels), with L2, balanced class weights and CV grouped by problem. The weights are applied unchanged, with the same GAP rule, so only the weighting differs (Figures 1-2).

PRMBench	PRM alone	TELE16	AUTO	LR (PRM800K)
Qwen-7B	68.01	68.26	69.87	67.13
Qwen-72B	69.49	67.80	70.18	68.00
PURE	66.24	67.63	69.06	64.89
RLHFlow	59.39	68.20	65.92	56.35

On PRMBench the LR is below AUTO on all 4 PRMs and even below the PRM alone.
On Socratic-PRMBench, where the telemetry is weaker, it is better than AUTO for the three strong PRMs, but beats the PRM alone only on Qwen-7B.
The PRM's share of the LR coefficients is 4.6% / 3.1% / 29.8% / 0.4%, so the labels do not move weight to the strong PRM either. It looks like a distribution-shift problem more than a label-free one.
In-domain labels (Figure 3): with labels from PRMBench itself (50/50 splits by source problem, 20 repetitions), about 50 labelled answers pass AUTO on 3 of 4 PRMs (100 for PURE), and all ~3,100 add +1.3 to +2.6.

2. GSP: what changed
Before (AUTO, Oct 22): L-SML [4] on the continuous scores. It groups the dependent signals and gives one fused score per step. How many steps to flag came from a separate heuristic on that score: Q80, then GAP, which always flags at least one step.
Now (GSP), I keep L-SML only for the grouping, and replace the rest with the binary-classifier theory:
Inside each group: for conditionally independent signals the off-diagonal covariance is rank one, and its leading vector is proportional to each signal's balanced accuracy [2]. That gives the within-group weights, and one score and one vote per group.
Across groups: the spectral method of Jaffe, Nadler and Kluger, "Estimating the Accuracies of Multiple Classifiers Without Labeled Data" [3], estimates each group's sensitivity and specificity, and the error prevalence, from the votes alone.
From these: the ranking is the log-odds-weighted sum of the group scores, and each step gets a posterior probability of being an error. The number of steps to flag in an answer is the rounded sum of its posteriors, so it can also be 0 (a clean answer).
I also added the raw PRM probability as an extra signal next to its per-answer normalized version.
Everything is fitted on one PRM x one benchmark, without labels, at the same cost as before.

Results on PRMBench (Figures 4-5):

PRMBench	PRM alone, native	PRM alone, GAP	Oct 22 fusion, Q80	Oct 22 fusion, GAP	GSP	GSP ranking + true count (uses labels)
Qwen-7B	65.49	68.01	68.25	70.40	71.44	75.86
Qwen-72B	68.18	69.49	68.90	71.09	72.58	77.73
PURE	65.31	66.24	67.29	69.51	69.94	73.99
RLHFlow	54.43	59.39	63.92	66.25	67.88	72.00

Within-answer AUC: GSP 0.840 / 0.853 / 0.818 / 0.790, against 0.824 / 0.828 / 0.799 / 0.765 for AUTO and 0.801 / 0.795 / 0.763 / 0.662 for the PRM alone.

Where the gain over AUTO comes from, one change at a time (Figure 6, PRMScore):
the raw PRM probability as an extra signal: +0.5 to +1.7
the GSP weights (ranking only, same GAP count): +0.0 to +1.0, and within-answer AUC +0.003 to +0.014
the GSP count instead of GAP: +0.1 to +0.5

Bottom line - GSP is the best label-free result I have on PRMBench, and the count now comes from the same estimates as the ranking rather than from a heuristic. But it still over-flags (about 2.1 to 2.5 steps per answer against 1.9 real errors), and on Socratic-PRMBench it is still below the PRM alone for Qwen-72B and PURE. All of this is development data that I have looked at many times.

Next: run GSP through the PRISM and CROP protocols and Hard2Verify for the comparison table, and work on the count.

Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.

Let's set a meeting, what works for you next week?
Thanks,
Omri

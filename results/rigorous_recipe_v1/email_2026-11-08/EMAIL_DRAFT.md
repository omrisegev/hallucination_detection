Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how is the little one doing? I hope the fever is long gone, that everything is fine now, and that you got some rest after a hard week. Wishing you all good health.

As promised after your question on Oct 29, I tried using labelled error-detection data to find the weights instead of finding them without labels. Below are the results, together with what I did since our meeting: a further improvement of the ranking, and an attempt at a principled rule for how many steps to flag in each answer, which does not work yet.

TL;DR:

Supervised weights do not solve the strong-PRM problem. An LR trained on PRM800K labels loses to our label-free fusion on PRMBench on all 4 PRMs, and does not give the strong PRMs more weight. Labels from PRMBench itself do help: about 50 labelled answers are enough to pass it.

The ranking improved again. The new version, which I call GSP (Grouped Spectral Posterior), reaches 71.4 / 72.6 / 69.9 / 67.9 PRMScore on PRMBench (Qwen-7B / Qwen-72B / PURE / RLHFlow), above the PRM + telemetry fusion I sent on Oct 22 on all 4 PRMs. On the same base PRM it is above PRISM, which retrains that PRM on PRM800K labels (71.4 vs 68.0), without any labels. The better ranking also holds on Socratic-PRMBench; on Hard2Verify (177 answers) it is mixed.

The count does not work yet. I estimate the number of erroneous steps per answer from Jaffe, Nadler and Kluger's spectral method [3]. On PRMBench it gets the overall error rate right but adds only +0.1 to +0.5 over GAP, and outside PRMBench it hurts in 7 of 8 PRM-benchmark pairs, because it under-estimates how many steps are wrong.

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

2. A better ranking
Before (AUTO, Oct 22): L-SML [4] on the continuous scores. It groups the dependent signals and gives one fused score per step.
Now (GSP): I keep L-SML only for the grouping. Inside each group, the weights come from the rank-one off-diagonal covariance of Parisi et al. [2]. Across groups, the spectral method of Jaffe, Nadler and Kluger, "Estimating the Accuracies of Multiple Classifiers Without Labeled Data" [3], estimates each group's sensitivity and specificity from its votes, and the ranking weighs the groups by the resulting log-odds. I also added the raw PRM probability as an extra signal next to its per-answer normalized version.

What each change adds on PRMBench, one at a time, with the same GAP count (Figure 6):
the raw PRM probability as an extra signal (my addition, not from the papers): +0.5 to +1.7 PRMScore
the weights from the papers [2, 3], together with a rank-based normalization of the channels: +0.0 to +1.0 PRMScore, and within-answer AUC +0.003 to +0.014
So the papers' contribution to the ranking on PRMBench is real but modest. Outside PRMBench the new ranking as a whole helps more: with the same GAP count, it is above AUTO on Socratic-PRMBench by +5.5 / +8.3 / +4.3 / +0.7, with within-answer AUC 0.826 / 0.812 / 0.733 / 0.596 against 0.722 / 0.661 / 0.660 / 0.595 (Figure 9), though it is still below the PRM alone for Qwen-72B and PURE there. On Hard2Verify it is +1.8 / -3.4 / +4.3 / +0.1, but that set has only 177 answers.

Results on PRMBench (Figures 4-5):

PRMBench	PRM alone, native	PRM alone, GAP	Oct 22 fusion, Q80	Oct 22 fusion, GAP	GSP
Qwen-7B	65.49	68.01	68.25	70.40	71.44
Qwen-72B	68.18	69.49	68.90	71.09	72.58
PURE	65.31	66.24	67.29	69.51	69.94
RLHFlow	54.43	59.39	63.92	66.25	67.88

Within-answer AUC: GSP 0.840 / 0.853 / 0.818 / 0.790, against 0.824 / 0.828 / 0.799 / 0.765 for AUTO and 0.801 / 0.795 / 0.763 / 0.662 for the PRM alone.

Against PRISM [5] (Figure 7). PRISM retrains Qwen2.5-Math-PRM-7B on PRM800K labels to reduce the PRM's over-credit of wrong steps, and moves it from 65.5 to 68.0 PRMScore, with FPR 47.1 at TPR 87.3. On the same PRM, without labels, GSP flags with TPR 88.6 and FPR 42.5, and at PRISM's TPR its FPR is 45.7. The gain is where PRISM aimed (Figure 8): Simplicity (redundant and circular steps) goes from 52.0 for the PRM to 72.2, against 59.7 for PRISM. The price is a small drop in Sensitivity on 3 of 4 PRMs (0.9 to 2.5). On ProcessBench, which asks for the first wrong step or "no error", neither method helps: PRISM stays at the PRM's level (about 73 F1), and GSP with the PRM deciding "no error" is below the PRM on 3 of 4 PRMs (69.7 vs 72.9 on Qwen-7B).

3. The count, and why it does not work yet
Until now, how many steps to flag came from a heuristic on the fused score (Q80, then GAP, which always flags at least one step). The idea was to get it from the same theory as the ranking: the spectral method [3] also estimates the error prevalence, which gives each step a posterior probability of being an error, and the number of steps to flag in an answer is the rounded sum of its posteriors.
On PRMBench the overall estimate is right (an error rate of 0.15 to 0.18, against 0.158), but per answer it is weak:
it adds only +0.1 to +0.5 over GAP, while flagging the true number of errors per answer with the same ranking would add about 4 to 5 more points
in principle it can say "no error", but in practice it almost never does: PRMBench has 934 clean answers out of 6,969, and GSP flags nothing in only 3 to 19 answers. This is what costs the Multi-Solutions category (from about 98-100 to 90-94)
Outside PRMBench it hurts (Figure 9): compared with the same ranking under GAP, -1.5 / -1.2 / -4.5 on Socratic-PRMBench (+1.5 on Qwen-7B) and -7 to -14 on Hard2Verify. It under-estimates the error rate: about 0.12 to 0.22 instead of 0.34 on Socratic-PRMBench (Qwen-7B is close, 0.32), and 0.18 to 0.20 instead of 0.40 on Hard2Verify, except RLHFlow, which over-estimates (0.85).
My reading of why: the theory assumes binary voters that are conditionally independent given the label. Here the votes come from continuous scores, the PRM enters twice (normalized and raw), and the groups share information such as step position. On telemetry alone, without the PRM, the estimate is off even on PRMBench.

Bottom line - since the meeting the ranking improved, beats PRISM on its own PRM without labels, and carries over to Socratic-PRMBench. The principled count is not there yet: it is right on average on PRMBench, but it does not separate clean answers and it breaks outside PRMBench, so for now GAP is still the better count. All of this is development data that I have looked at many times.

Next: a count whose error-rate estimate tracks the true rate outside PRMBench, and an explicit "no error" decision. Then choosing a benchmark we have not looked at for confirmation.

Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Let's set a meeting, what works for you next week?
Thanks,
Omri

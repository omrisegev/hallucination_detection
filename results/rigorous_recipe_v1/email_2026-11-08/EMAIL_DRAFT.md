Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how is the little one doing? I hope the fever is long gone, that everything is fine now, and that you got some rest after a hard week. Wishing you all good health.

As promised after your question on Oct 29, I tried learning the weights from labelled error data. Below are the results, together with what I did since our meeting: a better ranking, and an attempt at a principled rule for how many steps to flag, which does not work yet.

TL;DR:

Supervised weights do not help. An LR trained on PRM800K labels loses to our label-free fusion on PRMBench on all 4 PRMs. About 50 labelled answers from PRMBench itself do pass it.

The ranking improved again. The new version, GSP (Grouped Spectral Posterior), ranks the steps inside an answer with within-answer AUC 0.840 / 0.853 / 0.818 / 0.790 on PRMBench (Qwen-7B / Qwen-72B / PURE / RLHFlow), against 0.824 / 0.828 / 0.799 / 0.765 for AUTO and 0.801 / 0.795 / 0.763 / 0.662 for the PRM alone. It is also slightly above the fusion I sent on Oct 22 (0.838 / 0.843 / 0.816 / 0.775), which forced the PRM into its own group; GSP needs no such prior. In PRMScore, which also depends on how many steps are flagged, it reaches 71.4 / 72.6 / 69.9 / 67.9, and on the same base PRM it is above PRISM (71.4 vs 68.0, and 71.2 even with the old GAP count) without any labels. On Socratic-PRMBench the ranking is also well above AUTO.

The count does not work yet. Estimating the number of erroneous steps per answer with Jaffe, Nadler and Kluger's spectral method [3] gets the overall error rate right on PRMBench, but adds only +0.1 to +0.5 there and hurts outside PRMBench.

1. Supervised weights (Bracha's question)
The PRMs' own training data is not public, so I used PRM800K [1], the closest public set with human step labels. I took CROP's 8,000 answers, removed every problem that appears in a test set (823), and trained one logistic regression per PRM on exactly AUTO's inputs (the PRM score + 16 telemetry channels), with L2, balanced classes and CV grouped by problem. The weights are applied with the same GAP rule, so only the weighting differs (Figures 1-2).

PRMBench	PRM alone	TELE16	AUTO	LR (PRM800K)
Qwen-7B	68.01	68.26	69.87	67.13
Qwen-72B	69.49	67.80	70.18	68.00
PURE	66.24	67.63	69.06	64.89
RLHFlow	59.39	68.20	65.92	56.35

The LR is below AUTO, and even below the PRM alone, on all 4 PRMs. On Socratic-PRMBench it beats AUTO for the three strong PRMs but the PRM alone only on Qwen-7B. It also gives the PRM little weight (0.4% to 30% of the coefficients). This looks like distribution shift more than a lack of labels: with labels from PRMBench itself (Figure 3), about 50 labelled answers pass AUTO on 3 of 4 PRMs, and all ~3,100 add +1.3 to +2.6.

2. A better ranking
Before (AUTO: the Oct 22 fusion without forcing the PRM into its own group): L-SML [4] gives one fused score per step. Now (GSP): L-SML only groups the signals. Inside each group the weights come from the rank-one off-diagonal covariance of Parisi et al. [2]. Across groups, "Estimating the Accuracies of Multiple Classifiers Without Labeled Data" [3] estimates each group's sensitivity and specificity, and the groups are weighed by the resulting log-odds.

What each change adds on PRMBench, with the same GAP count (Figure 6):
the raw PRM probability as an extra signal (my addition): +0.5 to +1.7 PRMScore
the weights from the papers [2, 3]: +0.0 to +1.0 PRMScore, within-answer AUC +0.003 to +0.014
So on PRMBench the papers add a real but modest part (Figures 4-5 show all the rankings). Outside PRMBench the new ranking helps more: on Socratic-PRMBench its within-answer AUC is 0.826 / 0.812 / 0.733 / 0.596 against 0.722 / 0.661 / 0.660 / 0.595 for AUTO, and PRMScore +5.5 / +8.3 / +4.3 / +0.7 with the same GAP count (though still below the PRM alone for Qwen-72B and PURE); on Hard2Verify, only 177 answers, it is mixed (Figure 9).

Against PRISM [5] (Figures 7-8). PRISM retrains Qwen2.5-Math-PRM-7B on PRM800K labels and reaches 68.0 PRMScore, with FPR 47.1 at TPR 87.3. On the same PRM, without labels, GSP gets TPR 88.6 with FPR 42.5. The gain is where PRISM aimed: Simplicity (redundant and circular steps) goes from 52.0 for the PRM to 72.2, against 59.7 for PRISM, at the cost of 0.9 to 2.5 points of Sensitivity on 3 of 4 PRMs. On ProcessBench (first wrong step or "no error") neither helps: PRISM stays at the PRM's level, and GSP with the PRM deciding "no error" is below it on 3 of 4 PRMs (69.7 vs 72.9 on Qwen-7B).

3. The count, and why it does not work yet
So far the number of steps to flag came from a heuristic (Q80, then GAP). The idea was to take it from the same theory: [3] also estimates the error prevalence, so each step gets a posterior probability of being wrong, and the answer's count is the rounded sum of its posteriors.
On PRMBench the overall rate is right (0.15 to 0.18, against 0.158), but per answer it is weak: it adds only +0.1 to +0.5 over GAP, while the true number of errors per answer would add about 4 to 5 more points. It also almost never says "no error": 934 of 6,969 answers are clean, yet GSP leaves only 3 to 19 answers unflagged.
Outside PRMBench it under-estimates the error rate (0.12 to 0.22 instead of 0.34 on Socratic-PRMBench, 0.18 to 0.20 instead of 0.40 on Hard2Verify) and costs points against GAP in 7 of 8 cases, up to -14 on Hard2Verify (Figure 9).
My reading: the theory assumes binary, conditionally independent voters, while here the votes come from continuous scores, the PRM enters twice, and the groups share information such as step position.

Bottom line - the ranking improved, beats PRISM on its own PRM without labels, and carries over to Socratic-PRMBench. The principled count is not there yet, so for now GAP is still the better count. All of this is development data that I have looked at many times.

Next: a count that tracks the error rate outside PRMBench, with an explicit "no error" decision, and then a benchmark we have not looked at for confirmation.

Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Let's set a meeting, what works for you next week?
Thanks,
Omri

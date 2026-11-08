Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how is the little one doing? I hope the fever is long gone, that everything is fine now, and that you got some rest after a hard week. Wishing you all good health.

As promised after your question on Oct 29, I tried learning the weights from labelled error data. Below are the results, together with what I did since our meeting: a better ranking, and an attempt at a principled rule for how many steps to flag, which does not work yet.

TL;DR:

Supervised weights do not help. An LR trained on PRM800K labels, on the same inputs as the label-free fusion I sent on Oct 22, loses to it on PRMBench on all 4 PRMs. With labels from PRMBench itself, about 50 labelled answers only match it.

The ranking improved. The new fusion, GSP (Grouped Spectral Posterior), keeps the L-SML grouping and replaces its weights with the ones from Parisi et al. [2] and Jaffe et al. [3]. On PRMBench it ranks the steps inside an answer with within-answer AUC 0.840 / 0.853 / 0.818 / 0.790 (Qwen-7B / Qwen-72B / PURE / RLHFlow), against 0.838 / 0.843 / 0.816 / 0.775 for the Oct 22 fusion and 0.801 / 0.795 / 0.763 / 0.662 for the PRM alone. On PRMBench this is a small step, but it no longer needs any choice made by hand, and it is clearly better outside PRMBench (Socratic-PRMBench: 0.826 / 0.812 / 0.733 / 0.596 against 0.776 / 0.613 / 0.698 / 0.590). Its PRMScore is 71.4 / 72.6 / 69.9 / 67.9; on the same base PRM that is above PRISM (71.4 vs 68.0) without any labels.

The count does not work yet. Estimating the number of erroneous steps per answer with [3] gets the overall error rate right on PRMBench, but adds only +0.1 to +0.5 there and hurts outside PRMBench.

1. Supervised weights (Bracha's question)
The PRMs' own training data is not public, so I used PRM800K [1], the closest public set with human step labels. I took CROP's 8,000 answers, removed every problem that appears in a test set (823), and trained one logistic regression per PRM on exactly the inputs of the Oct 22 fusion (the PRM score + 16 telemetry channels), with L2, balanced classes and CV grouped by problem. The weights are applied with the same GAP count, so only the weighting differs (Figures 1-2).

PRMBench	PRM alone	Telemetry only	Oct 22 fusion	LR (PRM800K)
Qwen-7B	68.01	68.26	70.40	67.13
Qwen-72B	69.49	67.80	71.09	68.00
PURE	66.24	67.63	69.51	64.89
RLHFlow	59.39	68.20	66.25	56.35

The LR is below the label-free fusion, and even below the PRM alone, on all 4 PRMs. On Socratic-PRMBench it beats the label-free fusion for the three strong PRMs, but the PRM alone only on Qwen-7B and RLHFlow. It also gives the PRM little weight (0.4% to 30% of the coefficients). This looks like distribution shift more than a lack of labels: with labels from PRMBench itself (Figure 3), about 50 labelled answers roughly match the label-free fusion (-0.4 to +0.6), and all ~3,100 add +0.9 to +2.2, ahead in 20 of 20 random splits.

2. A better ranking
Both fusions start the same way: L-SML [4] splits the signals into groups of signals that depend on each other, and each step gets a weighted sum inside each group and then across the groups. They differ in the weights.

Oct 22: in both places a signal's weight was its entry in the leading eigenvector of the covariance with the diagonal removed, i.e. a signal counts as much as it agrees with the others. The grouping tended to put the PRM together with telemetry channels, where it was diluted, so I placed the PRM in a group of its own by hand.

Now (GSP), three changes:
(a) The raw PRM probability is added as a second PRM signal. Until now the PRM entered only after normalizing within each answer, which loses its absolute scale. The two PRM signals are strongly correlated, so the grouping now puts them in a group of their own on all 4 PRMs, with nothing set by hand.
(b) Inside a group, the weights come from fitting the rank-one off-diagonal covariance model of Parisi et al. [2]. In practice they stay close to equal.
(c) Across groups, each group is turned into an error / no-error vote, the method of [3] estimates each group's sensitivity and specificity without labels, and the groups are weighed by the resulting log-odds. These are the optimal weights if the groups are conditionally independent. For example, on Qwen-7B the PRM group is estimated to catch 80% of the errors and clear 97% of the correct steps and gets weight 2.4; a telemetry group estimated at 31% and 92% gets 0.82. The same estimates give each step a probability of being wrong, which is what the count in section 3 uses.

What each change adds on PRMBench, with the same GAP count (Figure 6):
the PRM separated by the data instead of by hand (a): +0.1 to +0.7 PRMScore, within-answer AUC -0.003 to +0.006, i.e. the same quality without the hand-made choice
the weights from the papers (b, c, which also rank-normalize the telemetry): +0.0 to +1.0 PRMScore, within-answer AUC +0.003 to +0.014
So on PRMBench the papers add a real but modest part (Figures 4-5). Outside PRMBench the new ranking helps more: on Socratic-PRMBench its official score is +4.1 / +11.3 / +2.8 / +1.3 over the Oct 22 fusion with the same GAP count (though still below the PRM alone for Qwen-72B and PURE); on Hard2Verify, only 177 answers, it is slightly higher on 3 of 4 PRMs, within noise (Figure 9).

Against PRISM [5] (Figures 7-8). PRISM retrains Qwen2.5-Math-PRM-7B on PRM800K labels and reaches 68.0 PRMScore, with FPR 47.1 at TPR 87.3. On the same PRM, without labels, GSP gets TPR 88.6 with FPR 42.5. The gain is where PRISM aimed: Simplicity (redundant and circular steps) goes from 52.0 for the PRM to 72.2, against 59.7 for PRISM, at the cost of 0.9 to 2.5 points of Sensitivity on 3 of 4 PRMs. On ProcessBench (first wrong step or "no error") neither helps: PRISM stays at the PRM's level, and GSP with the PRM deciding "no error" is below it on 3 of 4 PRMs (69.7 vs 72.9 on Qwen-7B).

3. The count, and why it does not work yet
So far the number of steps to flag came from a heuristic (Q80, then GAP). The idea was to take it from the same theory: [3] also estimates the error prevalence, so each step gets a posterior probability of being wrong, and the answer's count is the rounded sum of its posteriors.
On PRMBench the overall rate is right (0.15 to 0.18, against 0.158), but per answer it is weak: it adds only +0.1 to +0.5 over GAP, while the true number of errors per answer would add about 4 to 5 more points. It also almost never says "no error": 934 of 6,969 answers are clean, yet GSP leaves only 3 to 19 answers unflagged.
Outside PRMBench it under-estimates the error rate (0.12 to 0.22 instead of 0.34 on Socratic-PRMBench, 0.18 to 0.20 instead of 0.40 on Hard2Verify) and costs points against GAP in 7 of 8 cases, up to -14 on Hard2Verify (Figure 9).
My reading: the theory assumes binary, conditionally independent voters, while here the votes come from continuous scores and the groups share information such as step position.

Bottom line - the ranking improved over Oct 22, slightly on PRMBench and more on Socratic-PRMBench, without any choice made by hand, and beats PRISM on its own PRM without labels. The principled count is not there yet, so for now GAP is still the better count. All of this is development data that I have looked at many times.

Next: a count that tracks the error rate outside PRMBench, with an explicit "no error" decision, and then a benchmark we have not looked at for confirmation.

Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Let's set a meeting, what works for you next week?
Thanks,
Omri

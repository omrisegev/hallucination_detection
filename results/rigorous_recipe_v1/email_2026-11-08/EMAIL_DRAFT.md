Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how is the little one doing? I hope the fever is long gone, that everything is fine now, and that you got some rest after a hard week. Wishing you all good health.

As promised after your question on Oct 29, I tried learning the weights from labelled error data. Below are the results, together with what I did since our meeting: a better ranking, and an attempt at a principled rule for how many steps to flag, which does not work yet.

TL;DR:

a. Labels from another dataset do not replace the label-free weights. Learned from PRM800K, the weights are below both label-free fusions on PRMBench for all 4 PRMs and let more errors through; outside PRMBench the results are mixed.
b. The ranking improved, with nothing set by hand. The new fusion, GSP (Grouped Spectral Posterior), keeps the L-SML grouping but replaces its weights with label-free estimates from Parisi et al. [2] and Jaffe et al. [3], and feeds the signals in differently. On PRMBench it ranks slightly better than the Oct 22 fusion and beats PRISM on PRISM's own base PRM without labels. Outside PRMBench it is clearly better than the Oct 22 fusion, but in general no better than the PRM alone.
c. The count does not work yet.

1. Supervised weights (Bracha's question)
I learned the weights with a logistic regression (LR) on PRM800K [1], the closest public set with human step labels (the PRMs' own training data is not public), after removing every problem that also appears in a test benchmark. The LR gets exactly the same inputs as the new fusion (section 2) and is applied unchanged to each benchmark.
a. PRMBench: the LR is below both label-free fusions on all 4 PRMs, and at best level with the PRM alone (Figures 1-2).
b. It passes more errors: its FPR is clearly higher than both label-free fusions on all 4 PRMs, with no comparable gain in TPR, and on Qwen-7B it is also higher than PRISM's. Its own threshold (probability above 0.5) does not fix this (Figure 3).
c. Outside PRMBench the picture is mixed. On Socratic-PRMBench the LR is far above the Oct 22 fusion for the two Qwen PRMs and splits 2-2 with the new fusion; on Hard2Verify (177 answers) it is above the new fusion on all 4 PRMs, whose count fails there (section 3). Neither is consistently above the PRM alone.
d. It does give the PRM real weight, about 30% for every PRM; still, on PRMBench this does not help.
e. For PURE, PRM800K is the PRM's own training data, so this is Bracha's question in its most literal form; the result is the same.

[Figure 1: 01_lr_prmscore.png]
[Figure 2: 02_lr_within_auc.png]
[Figure 3: 03_lr_tpr_fpr.png]

As a side check, I also trained the LR on PRMBench's own labels (half of the problems, tested on the other half): with 50 labelled answers it is still below the new fusion, and with all ~3,100 it is ahead by only 0.4 to 1.2 points. So on PRMBench, labels from another dataset do not help, and even its own labels add little.

2. A better ranking
Both fusions use L-SML [4]: it splits the signals into groups of signals that depend on each other, and each step gets a weighted sum inside each group and then across the groups. Two things changed: the weights, and how the signals are fed in.

The weights:
a. Inside a group. Oct 22: a signal's weight was its entry in the leading eigenvector of the covariance with the diagonal removed, i.e. a signal counts as much as it agrees with the others. Now: the weights come from fitting the rank-one off-diagonal covariance model of Parisi et al. [2]. In practice they stay close to equal.
b. Across groups. Oct 22: the same eigenvector weights. Now: each group is turned into an error / no-error vote, the method of [3] estimates each group's sensitivity and specificity without labels, and the groups are weighed by the resulting log-odds. These are the optimal weights if the groups are conditionally independent. The same estimates also give each step a probability of being wrong, which section 3 uses.

The inputs:
a. Oct 22: every signal was normalized within its answer.
b. Now: each telemetry channel first goes through one fixed rank-to-normal transform over the whole dataset, and only then is normalized within its answer. The PRM enters twice: normalized within its answer, and as its raw probability, which keeps its absolute scale. The two PRM signals are strongly correlated, so the grouping puts them in a group of their own. On Oct 22 I had to place the PRM in its own group by hand.

What each change gives (Figure 4, within-answer AUC):
a. Alone, neither change does much. The new weights on the Oct 22 inputs do not beat the Oct 22 fusion on PRMBench and are mixed on Socratic-PRMBench. The new inputs with the Oct 22 weights are close to the Oct 22 fusion on PRMBench and close only part of the gap outside it.
b. Together they give the gain. On PRMBench GSP is slightly above the Oct 22 fusion on all 4 PRMs. On Socratic-PRMBench the gain is large on 3 of 4 PRMs: for the two Qwen PRMs GSP reaches the PRM alone, which the Oct 22 fusion was far below, while for PURE it stays below it.

[Figure 4: 04_ranking_inputs_vs_weights.png]

On the official metric GSP is above the Oct 22 fusion on PRMBench on all 4 PRMs (Figure 5). Outside PRMBench, with the same GAP count, the GSP ranking is above the Oct 22 fusion on Socratic-PRMBench on all 4 PRMs, but above the PRM alone only for Qwen-7B and RLHFlow. Hard2Verify has only 177 answers and its differences are within noise (Figure 8).

[Figure 5: 05_prmbench_prmscore.png]

Against PRISM [5]. PRISM retrains Qwen2.5-Math-PRM-7B on PRM800K labels and reaches 68.0 PRMScore. On the same PRM, without labels, GSP reaches 71.4, with both a higher TPR and a lower FPR (Figure 6). The gain is where PRISM aimed, Simplicity (redundant and circular steps), at a small cost in Sensitivity on 3 of 4 PRMs (Figure 7). On ProcessBench (first wrong step or "no error") neither helps: PRISM stays at the PRM's level, and GSP, with the PRM deciding "no error", is below the PRM alone on 3 of 4 PRMs.

[Figure 6: 06_prism_tpr_fpr.png]
[Figure 7: 07_categories.png]

3. The count, and why it does not work yet
So far the number of steps to flag came from a heuristic (GAP). The idea was to take it from the same theory: [3] also estimates the error prevalence, so each step gets a posterior probability of being wrong, and the answer's count is the rounded sum of its posteriors.
a. On PRMBench the overall error rate comes out right, but per answer the count is weak: it adds less than a point over GAP, while the true number of errors per answer would add 4 to 5 more points (Figure 5).
b. It almost never says "no error": 934 of the 6,969 answers are clean, yet GSP leaves only 3 to 19 answers unflagged.
c. Outside PRMBench it estimates about half the true error rate and loses to GAP in 7 of 8 cases (Figure 8).
My reading: the theory assumes binary, conditionally independent votes, while here the votes come from continuous scores and the groups share information such as step position.

[Figure 8: 08_out_of_prmbench.png]

Bottom line - the ranking improved over Oct 22 with nothing set by hand, slightly on PRMBench and more outside it, and it beats PRISM on its own PRM without labels. The count is not there yet: I am still working on the rule, and until then GAP is the better count.

[1] Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
[2] Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
[3] Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
[4] Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
[5] Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Let's set a meeting, what works for you next week?
Thanks,
Omri

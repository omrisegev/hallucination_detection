Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how are you? I hope that everything is fine now with your young child. Wishing you all good health.

I wanted to share what I've been working on since we last talked. Mostly, I've been trying to develop a rule for how many steps to mark as errors in each answer, based on the theory behind the unsupervised model we use (SML and its variants). The bottom line is that I haven't found a good rule yet, but along the way I improved the ranking of the steps.

Before that, Bracha, I ran the experiment you asked about on Oct 29: learning the weights from labelled error data instead of without labels. It comes first below.

1. Supervised weights (Bracha's question)
I trained a logistic regression (LR) on PRM800K [1], the closest public set with human step labels, after removing every problem that also appears in a test benchmark. It gets the same inputs as GSP, the new label-free fusion described in section 2, and is applied unchanged to each benchmark.
a. PRMBench: the LR is below both label-free fusions on all 4 PRMs, and at best level with the PRM alone (Figure 1).
b. It also lets more errors through: its FPR is higher than both label-free fusions on all 4 PRMs (Figure 2).
c. Outside PRMBench (Socratic-PRMBench, Hard2Verify) the results are mixed.
d. For PURE, PRM800K is the PRM's own training data, so this is your question in its most literal form; the result is the same. PRMBench itself is built from PRM800K problems, so PURE's PRMBench numbers are probably optimistic.
With PRMBench's own labels instead (learned on half of the problems, tested on the other half), the LR needs more than 50 labelled answers to pass GSP, and with all ~3,100 it is ahead by only 0.4 to 1.2 points.

[Figure 1: 01_official_metric.png]
[Figure 2: 02_tpr_fpr.png]

2. A better ranking
Both label-free fusions (Oct 22 and GSP) use L-SML [4], which groups the signals that depend on each other and sums them within and across the groups. GSP (Grouped Spectral Posterior) changes the weights:
a. Inside a group: the rank-one fit of Parisi et al. [2] instead of the leading eigenvector.
b. Across groups: each group votes error / no error, the method of [3] estimates each group's sensitivity and specificity without labels, and the groups are weighted by the resulting log-odds.
It also changes the inputs: each telemetry channel first goes through a fixed rank-to-normal transform, and the PRM also enters as its raw probability. The grouping now puts the PRM in a group of its own, which I did by hand on Oct 22. Each change alone does little; together they give the gain.

On PRMBench GSP is above the Oct 22 fusion on all 4 PRMs. On Qwen2.5-Math-PRM-7B it reaches 71.4 PRMScore without labels, against 68.0 for PRISM [5], which retrains the same PRM on PRM800K labels, with both a higher TPR and a lower FPR (Figure 2). Outside PRMBench GSP ranks the steps better than the Oct 22 fusion, but its count hurts there (section 3), and in general it is not better than the PRM alone.

3. The count
[3] also estimates the error rate, so each step gets a probability of being wrong, and the answer's count is the rounded sum of these probabilities.
a. On PRMBench it adds less than a point over the GAP heuristic, while the true number of errors per answer would add 4 to 5 points (Figure 3).
b. It almost never says "no error".
c. Outside PRMBench it estimates about half the true error rate and loses to GAP in 7 of 8 cases.

[Figure 3: 03_prmbench_count.png]

Bottom line - the ranking improved over Oct 22 with nothing set by hand, and it beats PRISM on its own PRM without labels. I am still working on the count, and I am moving the external evaluation to ProcessBench, the standard benchmark in PRM papers.

[1] Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
[2] Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
[3] Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
[4] Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
[5] Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Let's set a meeting, what works for you next week?
Thanks,
Omri

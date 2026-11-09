Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how are you? I hope that everything is fine now with your young child. Wishing you all good health.

I wanted to share what I've been working on since we last talked. Mostly, I've been trying to develop a rule for how many steps to mark as errors in each answer, based on the theory behind the unsupervised model we use (SML and its variants). The bottom line is that I haven't found a good rule yet, but along the way I improved the ranking of the steps.

Before that, Bracha, I ran the experiment you asked about on Oct 29: learning the weights from labelled error data instead of without labels. It comes first below.

1. Learning the weights from labels (Bracha's question)
I trained a logistic regression (LR) on PRM800K [1]. It's the closest public dataset with human step labels, and I removed every problem that also appears in one of the test benchmarks. The LR gets the same inputs as GSP, the new label-free fusion I describe in section 2, and I applied it unchanged to each benchmark. What I found:
a. On PRMBench the LR is below both label-free fusions on all 4 PRMs, and at best level with the PRM alone (Figure 1).
b. It also lets more errors through: its FPR is higher than both label-free fusions on all 4 PRMs (Figure 2).
c. Outside PRMBench (Socratic-PRMBench, Hard2Verify) the picture is mixed.
d. PURE was trained on PRM800K, so for PURE this is your question in its most literal form, and the result is the same. One caveat: PRMBench is built from PRM800K problems, so PURE's PRMBench numbers are probably optimistic.
I also tried PRMBench's own labels (training on half of the problems and testing on the other half). The LR needs more than 50 labelled answers to pass GSP, and even with all ~3,100 it's ahead by only 0.4 to 1.2 points.

[Figure 1: 01_official_metric.png]
[Figure 2: 02_tpr_fpr.png]

2. A better ranking
Both label-free fusions (Oct 22 and GSP) are built on L-SML [4]: it groups the signals that depend on each other and combines them within and across the groups. In GSP (Grouped Spectral Posterior) I changed how the weights are set:
a. Inside a group, I use the rank-one fit of Parisi et al. [2] instead of the leading eigenvector.
b. Across groups, each group votes error / no error, the method of [3] estimates each group's sensitivity and specificity without labels, and I weight the groups by the resulting log-odds.
I also changed the inputs: each telemetry channel first goes through a fixed rank-to-normal transform, and the PRM also enters as its raw probability. With these inputs the grouping puts the PRM in a group of its own automatically; on Oct 22 I had to do that by hand. Each change alone does little; together they give the gain.

On PRMBench GSP is above the Oct 22 fusion on all 4 PRMs. On Qwen2.5-Math-PRM-7B it reaches 71.4 PRMScore without labels, compared to 68.0 for PRISM [5], which retrains the same PRM on PRM800K labels. GSP also has both a higher TPR and a lower FPR there (Figure 2). Outside PRMBench GSP ranks the steps better than the Oct 22 fusion, but its count hurts there (section 3), and overall it's not better than the PRM alone.

3. How many steps to mark
This is where most of my time went. The method of [3] also estimates the error rate, so each step gets a probability of being wrong, and I set the answer's count to the rounded sum of these probabilities. So far it doesn't work well:
a. On PRMBench it adds less than a point over the GAP heuristic, while knowing the true number of errors per answer would add 4 to 5 points (Figure 3).
b. It almost never says "no error".
c. Outside PRMBench it estimates only about half the true error rate, and loses to GAP in 7 of 8 cases.

[Figure 3: 03_prmbench_count.png]

To sum up - the ranking improved over Oct 22 with nothing set by hand, and without labels it beats PRISM on PRISM's own PRM. I'm still working on the count. I'm also moving the external evaluation to ProcessBench, since it's the standard benchmark in PRM papers.

[1] Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
[2] Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
[3] Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
[4] Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
[5] Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Would love to set a meeting - what works for you next week?
Thanks,
Omri

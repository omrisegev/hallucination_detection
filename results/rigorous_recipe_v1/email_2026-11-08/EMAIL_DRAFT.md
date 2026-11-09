Subject: LLM Hallucinations - prm boosting: supervised weights, better ranking, and the count

Hi Ofir, Bracha and Amir,

Bracha, first of all - how are you? I hope that everything is fine now with your young child. Wishing you all good health.

I wanted to share what I've been working on since we last talked. Mostly, I've been trying to develop a rule for how many steps to mark as errors in each answer, based on the theory behind the unsupervised model we use (SML and its variants). The bottom line is that I haven't found a good rule yet, but along the way I improved the ranking of the steps.

Before that, Bracha, I ran the experiment you asked about on Oct 29: learning the weights from labelled error data instead of without labels. It comes first below.

1. Learning the weights from labels (Bracha's question)
I trained a logistic regression (LR) on PRM800K [1]. It's the closest public dataset with human step labels, and I removed every problem that also appears in one of the test benchmarks. The LR gets the same inputs as GSP, the new label-free fusion in section 2 (Table 1, step 1), and I applied it unchanged to each benchmark. What I found:
a. On PRMBench the LR is below both label-free fusions on all 4 PRMs, and at best level with the PRM alone (Figure 1).
b. It also lets more errors through: its FPR is higher than both label-free fusions on all 4 PRMs (Figure 2).
c. Outside PRMBench (Socratic-PRMBench, Hard2Verify) the picture is mixed.
d. PURE was trained on PRM800K, so for PURE this is your question in its most literal form, and the result is the same. One caveat: PRMBench is built from PRM800K problems, so PURE's PRMBench numbers are probably optimistic.
I also tried PRMBench's own labels (training on half of the problems and testing on the other half). The LR needs more than 50 labelled answers to pass GSP, and even with all ~3,100 it's ahead by only 0.4 to 1.2 points.

[Figure 1: 01_official_metric.png]
[Figure 2: 02_tpr_fpr.png]

2. Toward a rule for how many steps to mark
To decide how many steps to mark, I wanted to use the estimates the unsupervised model already produces: how accurate each signal is, and how common errors are (Jaffe et al. [3]). For these estimates to have a chance of being right, I rebuilt each step of the fusion to follow the papers [2-4]. I call the result GSP (Grouped Spectral Posterior). Table 1 puts each step next to the previous version (simple L-SML), with its equations and source.

[Table 1: 00_algorithm_table.png]

Figure 3 keeps the count fixed (GAP for all) and separates the inputs (step 1) from the weights (steps 3-4): the new inputs help with either weights, and the weights from the papers help only on top of the new inputs.

[Figure 3: 03_inputs_vs_weights.png]

Here is where things stand:
Ranking - improved. On PRMBench GSP is above the previous version (simple L-SML) on all 4 PRMs, both in within-answer AUC and in PRMScore (Figures 1 and 3). On Qwen2.5-Math-PRM-7B it reaches 71.4 without labels, against 68.0 for PRISM [5], which retrains the same PRM on PRM800K labels (Figure 2). Outside PRMBench it also ranks better than the previous version, but it is not better than the PRM alone.
Count - not yet. On PRMBench the count from step 5 adds less than a point over GAP, while the true count would add 4 to 5 points (Figure 4). It almost never says "no error", and outside PRMBench it estimates only about half the true error rate.

[Figure 4: 04_prmbench_count.png]

To sum up - the ranking improved over the previous version with nothing set by hand, and without labels it beats PRISM on PRISM's own PRM. I'm still working on the count, and I'm moving the external evaluation to ProcessBench, the standard benchmark in PRM papers.

[1] Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
[2] Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
[3] Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
[4] Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
[5] Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Would love to set a meeting - what works for you next week?
Thanks,
Omri

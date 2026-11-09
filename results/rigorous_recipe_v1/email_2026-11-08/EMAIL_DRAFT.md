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

2. Toward a rule for how many steps to mark
To decide how many steps to mark, I wanted to use the estimates the unsupervised model already produces: how accurate each signal is, and how common errors are (Jaffe et al. [3], Sections 3 and 4.1). For these estimates to have a chance of being right, I brought the fusion closer to the papers' own steps and assumptions. I call the result GSP (Grouped Spectral Posterior). Step by step:

| Step | Oct 22 | Now (GSP) | Why |
|---|---|---|---|
| 1. Preprocessing | PRM score and 16 telemetry channels, each z-scored within its answer | PRM also enters as its raw probability (standardized over the whole dataset). Telemetry: one fixed rank-to-normal transform over the dataset, then z-scored within its answer | Normalizing within the answer hides how many errors it has; the raw PRM keeps that level for the error-rate estimate |
| 2. Grouping | L-SML grouping of dependent signals [4]; the PRM put in its own group by hand | Same L-SML grouping; the PRM gets its own group automatically | L-SML is the paper's answer to signals that are not independent, like ours ([4], Section 2) |
| 3. Within-group fusion | Leading eigenvector of the group's covariance | Rank-one fit of the off-diagonal covariance (Parisi et al. [2]) | Under the model only the off-diagonal part is rank one ([4], Section 4, Algorithm 2) |
| 4. Between-group fusion | Leading eigenvector again, on the group scores (linear) | Each group votes error / no error; [3] estimates each group's sensitivity and specificity and the error rate; the groups are combined by maximum likelihood (log-odds weights) | [4], Section 4 and Eq. 19; [3], Sections 3 and 4.1 |
| 5. How many steps to flag in an answer | Q80 or GAP heuristic (GAP always flags at least one step) | Each step's estimated probability of error from step 4; the count is their rounded sum, and can be 0 | Uses the error rate estimated in step 4 instead of a fixed rule |

Figure 3 keeps step 5 fixed (GAP for all) and separates step 1 from steps 3-4: the new inputs help with either weights, and the weights from the papers help only on top of the new inputs.

[Figure 3: 03_inputs_vs_weights.png]

Here is where things stand:
Ranking - improved. On PRMBench GSP is above the Oct 22 fusion on all 4 PRMs, both in within-answer AUC and in PRMScore (Figures 1 and 3). On Qwen2.5-Math-PRM-7B it reaches 71.4 without labels, against 68.0 for PRISM [5], which retrains the same PRM on PRM800K labels (Figure 2). Outside PRMBench it also ranks better than Oct 22, but it is not better than the PRM alone.
Count - not yet. Each step gets an estimated probability of error, and the count is their rounded sum. On PRMBench this adds less than a point over GAP, while the true count would add 4 to 5 points (Figure 4). It almost never says "no error", and outside PRMBench it estimates only about half the true error rate.

[Figure 4: 04_prmbench_count.png]

To sum up - the ranking improved over Oct 22 with nothing set by hand, and without labels it beats PRISM on PRISM's own PRM. I'm still working on the count, and I'm moving the external evaluation to ProcessBench, the standard benchmark in PRM papers.

[1] Lightman et al. Let's Verify Step by Step. ICLR 2024, arXiv:2305.20050.
[2] Parisi, Strino, Nadler, Kluger. Ranking and Combining Multiple Predictors Without Labeled Data. PNAS 2014, arXiv:1303.3257.
[3] Jaffe, Nadler, Kluger. Estimating the Accuracies of Multiple Classifiers Without Labeled Data. AISTATS 2015, arXiv:1407.7644.
[4] Jaffe, Fetaya, Nadler, Jiang, Kluger. Unsupervised Ensemble Learning with Dependent Classifiers. AISTATS 2016, arXiv:1510.05830.
[5] Agrawal et al. PRISM: The Hidden Bias of PRMs. arXiv:2606.09078, 2026.

Would love to set a meeting - what works for you next week?
Thanks,
Omri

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

Notation: step t of an answer with n steps, signal j with value x_tj, PRM error probability p_t = 1 - reward, y_t = +1 if step t is an error.

| Step | Oct 22 | Now (GSP) | Now, in equations | Why |
|---|---|---|---|---|
| 1. Preprocessing | PRM score and 16 telemetry channels, each z-scored within its answer: z_tj = (x_tj - mean_answer) / sd_answer | PRM also enters as its raw probability, standardized over the whole dataset. Telemetry: one fixed rank-to-normal transform over the dataset, then z-scored within its answer | x~_tj = Φ^-1( F_j(x_tj) ), F_j = empirical CDF of signal j over the dataset, then z-scored within the answer; PRM columns: z(p_t) within the answer and (p_t - mean p) / sd p over the dataset | Normalizing within the answer hides how many errors it has; the raw PRM keeps that level for the error-rate estimate |
| 2. Grouping | L-SML grouping of dependent signals [4]; the PRM put in its own group by hand | Same L-SML grouping; the PRM gets its own group automatically | Off the diagonal, Cov(i, j) = v_on_i v_on_j if c(i) = c(j), and v_off_i v_off_j otherwise ([4], Lemma 1, Eq. 10); the assignment c and the number of groups K are fitted to this structure | L-SML is the paper's answer to signals that are not independent, like ours ([4], Section 2) |
| 3. Within-group fusion | Group score s_g = Σ_j v_j z_j, v = leading eigenvector of the group's covariance | Rank-one fit of the off-diagonal covariance (Parisi et al. [2]); the group gets a score and a vote | Each signal is first oriented by the sign of its correlation with the L-SML score and standardized over the dataset. u = argmin Σ_{i≠j in g} (C_ij - u_i u_j)^2, w_j = abs(u_j) / Σ abs(u); score s_g = Σ_j w_j x~_j; vote α_g = sign( Σ_j w_j a_j ), with a_j = +1 / -1 the member's own vote (GAP, or p_t > 0.5 for the raw PRM) | Under the model only the off-diagonal part is rank one ([4], Section 4, Algorithm 2) |
| 4. Between-group fusion | Linear: S = Σ_g λ_g s_g, λ = leading eigenvector of the covariance of the group scores | The group votes go through [3]: each group's sensitivity and specificity and the error rate, without labels; the groups are combined by maximum likelihood | With δ_g = ψ_g + η_g - 1 and b = 2π - 1: Cov(α_g, α_h) = (1 - b^2) δ_g δ_h and E[α_g α_h α_k] (centered) = -2b (1 - b^2) δ_g δ_h δ_k give π, ψ_g, η_g ([3], Sections 3 and 4.1). Rank S_t = Σ_g λ_g s_gt with λ_g = ½ (logit ψ_g + logit η_g); posterior q_t = P(y_t = +1 given α_t) | [4], Section 4 and Eq. 19 |
| 5. How many steps to flag in an answer | GAP: sort S_(1) ≥ ... ≥ S_(n), k = argmax over i ≤ ⌈n/2⌉ of (S_(i) - S_(i+1)), so always at least one flag. Q80: flag every step with S_t above the 80th percentile of the dataset | The count comes from the estimated error probabilities of step 4, and can be 0 | k = round( Σ_t q_t ); flag the k steps with the highest S_t | Uses the error rate estimated in step 4 instead of a fixed rule |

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

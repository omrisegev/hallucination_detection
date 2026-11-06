# Synthesis of six reviews of the rigorous-recipe line (Steps 495–511), 2026-11-06

Repo worktree: /Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe. Results: results/rigorous_recipe_v1/*.
Scratch results of the reviewers: /private/tmp/claude-501/-Users-osegev--claude-spares-spare-gKviyQ/90b63fca-91f4-4fc5-9808-c13dc1b934d7/scratchpad/{review_q1..q5,papers_cmp,lit_within}.
Cell order everywhere: PRMBench R1 Qwen-7B / Qwen-72B / PURE / RLHFlow | Socratic R0 same order. * = paired-bootstrap 95% CI excludes 0 (CIs fix the fit; no refit variance; 4 PRMs score the same answers, so cells are correlated).

## Carries
- C10 PRMScore: 71.47 / 73.06 / 69.93 / 67.20 | 72.69 / 60.14 / 67.38 / 55.87.
- C4 (members oriented by corr with the L-SML score s, equal mean) minus C10: +0.30* / −0.21* / 0 / +0.35* | −1.18* / 0 / 0 / −0.42*.
- C13 (group vote = GAP on the group score) minus C10: −0.53* / −1.66* / −0.41* / −1.50* | −3.60* / −0.27 / −0.16 / −13.24* (label switch on Socratic RLHFlow).
- Historical: AUTO+GAP 69.87 / 70.18 / 69.06 / 65.92 | 65.48 / 60.41 / 63.45 / 57.66; TELE16+GAP 69.26 / 69.68 / 68.71 / 66.17 | …
  C10 − AUTO: PRMBench +1.61 / +2.88 / +0.87 / +1.27 (all CI > 0); Socratic +7.21 / −0.27 (n.s.) / +3.92 / −1.79*.
  C10 − TELE16: PRMBench +2.21 / +3.37 / +1.22 / +1.02; Socratic +8.22 / +1.49 / +3.46 / −1.66.
- Plain PRM native PRMBench 65.49 / 68.18 / 65.31 / 54.43; on Socratic Qwen-72B the native PRM beats C10 by 11.81 [10.94, 12.73].

## Q1 (recurring open points), Q3 (theory critiques)
- Most critiques were NOT answered; they became declared conventions (answer-z, GAP quota with at least one flag per channel per answer and the ceil(n/2) cap, two-member PRM group, AND tie, within-group mean, round(ΣP)+top-k) or remain unresolved (prevalence identifiability, conditional independence across groups and steps, calibration, partition/K stability, v/(1−v²) weight correction, equal-vs-spectral cross weights never isolated, refit bootstrap never done, forking paths, label-switch collapse not guarded).
- Theoretically grounded parts today: the Jaffe-2016 partition, the Jaffe-2015 cross-group spectral fit, member signs from the Parisi rank-one fit (but see Q2), dropping max(1).
- Level group gets the top cross weight in 5/8 cells; C10 Socratic RLHFlow is degenerate (level weight 4.47 vs PRM 0.28, prevalence .118 vs true .343, ranking corr with position −0.46) but the collapse flag does not catch it.

## Q2 (implementation correctness)
- Reruns of 5 cells match stored RESULTS.json in 2,648/2,648 fields; no label leakage; plug_in orientation correct.
- MOST IMPORTANT (I re-ran it myself): C10's premise "8 of 10 non-rank-one groups were sign errors" is contradicted by a labelled check. In 9 of 10 members C10 flips, the C4 sign had within-AUC .55–.61 (aligned with errors) and C10 makes them .39–.45. The within-group rank-one sign pattern follows a shared factor that is not the error. (scratchpad/review_q2/flip_check.py)
- Stage 4 headline overstated: even labelled oracle thresholds lose on PRMBench under the direct and isotonic rules, so the binding constraint is "global threshold on answer-normalized scores", not only calibration.
- Step 509: "6 of 8 Socratic" ranking losses should read 7/8 negative, 4/8 significant. Step 510's Socratic forward-extension gain may be count correction + position prior.

## Q4 (cross-stage reuse; tested in scratch, 8 cells)
- GVPAIR (C13's group-score vote only in two-member groups) − C10: −0.23* / −0.64* / −0.08 / −0.18 | −0.53* / +1.90* / +0.13 / +0.29; beats C13 in 7/8; no collapse (Socratic RLHFlow 56.16).
- TIEGV (C10 but C13's vote at ties) − C10: −0.23* / −0.52* / −0.06 / −0.44* | −0.50* / +2.01* / −0.54* / +0.29.
- GVBIG reproduces all of C13's Socratic damage: the group-score vote in groups of >= 3 causes the collapse.
- C5 (Jaffe-2016 within-group SML on votes) on C10 orientation − C10: −0.70* / −0.91* / −0.11 / −1.51* | −2.92* / +0.28* / +0.26 / −0.99*; with any threshold still below C10 on PRMBench.
- Isotonic per-answer count: −2.35 to −3.24 on PRMBench.
- Every rule that raises the count helps Socratic (undercount: C10 flags/err .67/.67/.50 on Qwen-72B/PURE/RLHFlow) and hurts PRMBench (labelled count-rule ceiling +0.23). One problem, several symptoms.

## Q5 (TPR/FPR gain of C13)
- C13's better votes (J up) do not reach PRMScore: the weight formula ½(logit ψ + logit η) is not monotone in J; the spectral estimates overstate ψ (+.08–.20); prevalence follows the vote rate. With oracle ψ/η/prevalence C13 − C10 is still about −0.2 on PRMBench. The only place the gain shows: the posterior P ranks better (within-AUC +.013–.025), but P is never the ranking. Parisi weights ψ+η−1 on C13 do not help.

## Literature within-group weights (my test, scratchpad/lit_within; one change, count rule unchanged)
- C10.Us = Parisi 2014 rank-one loadings |u| of the group's continuous members as group-score weights (pairs keep equal), vote unchanged: vs C10 0.00 / −0.15* / +0.04 / −0.11* | +0.07 / +0.05 / −0.21* / +0.09; within-AUC changes ≤ .003. Prevalence and count identical.
- C10.U (same weights also for the vote): −0.11 / −0.58* / +0.01 / +0.10 | −0.65* / +0.29* / −0.76* / +0.09.
- C4.Us (C4 orientation + |u| weights) vs C10: +0.03 / −0.28* / +0.04 / +0.34* | −1.17* / +0.05 / −0.21* / −0.42*.
- C4.U vs C10: −0.04 / −0.48* / +0.01 / +0.68* | −0.61* / +0.29* / −0.76* / −0.42*.

## Papers (published, not reproduced; access differs)
- PRMBench: C10 above every published PRM/critic on Qwen-7B/72B/PURE (PRISM 68.0 supervised retraining; R-PRM 66.8; o1-mini/Gemini 68.8); RLHFlow 67.20. At PRISM's operating point C10 (Qwen-7B) FPR 42.09 / TPR 88.50 vs PRISM 47.13 / 87.30. Categories vs PRISM: NR +17.2, NCL +6.6, MS −8.6.
- CROP: C10 keeps 24.0% of the prefix at risk ~5% vs Trace+PRM 21.8% (label-calibrated); pooled AUROC .808 vs .834.
- Socratic: Qwen-7B C10 72.69 vs published PRM 68.0 and GPT-4o 70.8; RLHFlow 55.87 vs 48.8; but Qwen-72B C10 is 11.8 below the native PRM.
- Fairness: our recipe was developed on these PRMBench data (in-sample); PRISM/R-PRM retrain on PRM800K labels.

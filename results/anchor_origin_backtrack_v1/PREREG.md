# Pre-registration: anchor -> origin backtrack readout (step 2), ProcessBench dev

Written 2026-12-19, BEFORE any label-using computation in this experiment (step 1 lag analysis included).
Commit of this file = the frozen rule. No change after labels are seen. CPU only.

## Inputs
- Score: stored TELE_N16 (L-SML R0 over 16 standalone Qwen2.5-Math-7B-Instruct channels, label-free, method of record),
  file SCORES_sa_qwen_prm_processbench.npz (`score__TELE_N16`). Higher = more suspicious.
- Population for evaluation: ProcessBench dev half (SPLIT.json, 1,695 answers), wrong answers only (first-error label exists).
- Labels: gold step correctness (crop_ares_v1/gold/processbench.json); origin k = first incorrect step (0-based).

## Rule (label-free, no tuned parameter)
1. Anchor a (stage A). Primary: GAP first flag. Sort the answer's scores descending; km = min(ceil(m/2), m-1);
   K = 1 + argmax over the first km sorted gaps; flag top-K; a = smallest flagged index. m = 1 -> a = 0.
   Secondary (context, because the .37 reference is argmax): a = argmax step (ties -> earliest).
2. Detrend (label-free): for each step position p = min(j, 30), compute mean mu_p and sd sd_p of TELE_N16 over ALL
   3,400 ProcessBench answers (no labels). r_j = (s_j - mu_p) / sd_p.
3. Backtrack (stage B): b = a; while b >= 1 and r_{b-1} > 0: b = b - 1. Flag b.
   Meaning: walk back from the anchor while the detrended signal stays above the typical level for that position;
   b = the step where the elevated run that ends at the anchor starts.

## Metric and go rule
- hit@1 = mean over dev wrong answers of 1[b == k].
- Paired difference vs the stage-A anchor alone, question-group bootstrap (2,000 draws, seed 20261219), 95% percentile CI.
- GO if BOTH: (i) hit@1(backtrack, GAP anchor) >= 0.40, and (ii) CI of [backtrack - GAP anchor] has lower bound > 0.
- Also reported (no decision): share of flags before the origin (harm for RL credit), lag distribution after backtrack,
  same rule on PRM-7B / PRM-72B scores (context only), full 3,400 set (context only).
- Test half is not touched.

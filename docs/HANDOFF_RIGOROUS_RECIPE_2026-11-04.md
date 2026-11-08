# Handoff prompt: rigorous recipe, after the within-group rule work (Steps 495–501)

Paste everything below the line into the next agent's first message.

---

You are continuing the "rigorous recipe" plan for Omri's thesis: label-free step-level error
localization with one PRM per cell. The metric is the official PRMScore = 50·(F1_err + F1_valid).
PRMBench is primary; Socratic is the transfer / overfitting check. Talk to Omri in **Hebrew**,
plain language first (see CLAUDE.md "Communication style").

## Where you work

- **Worktree:** `/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe`
- **Branch:** `claude/rigorous-recipe-2026-11-04`, created from `1f603c50` (the theory audit).
  HEAD is at `443f5560`, tag `rigorous-drop-nonrank1`, unless later commits exist; check `git log`.
- **Python:** `/Users/osegev/Desktop/hallucination_detection/.venv/bin/python`
- **Data:** `COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data`
- `spectral_utils/fusion_utils.py` shows as modified only because of CRLF normalization. Do not commit it.
- Pushing is blocked by DLP and needs IT. Do not try to get around it.

## Read first, in order

1. `docs/experiments/RIGOROUS_RECIPE_PLAN_2026-11-04_HE.md`: the approved plan and its status table.
2. `results/theory_audit_2026-11-04/SUMMARY_HE.md`: the original three-agent audit and why we are doing this.
3. `results/rigorous_recipe_v1/review_after_stage2/SUMMARY_HE.md`: the map from each audit issue to what was tried. It also covers the check that L-SML 2016 has **no EM**: grouping, then within/cross spectral stages from Jaffe 2015, then Eq. 19.
4. `results/rigorous_recipe_v1/c4_frozen/SUMMARY_HE.md`: C4, the current leading candidate.
5. `results/rigorous_recipe_v1/within_group_sml/SUMMARY_HE.md`: C5–C9, the within-group rule studies.
6. HISTORY.md Steps 495–501 and the top of PROGRESS.md.

## Pipeline and shared code

- `results/rigorous_recipe_v1/rr_common.py` contains `Cell`, `build_R1`, `lsml`, `votes`, `group_votes`, `spectral_count`, `stats`, `point`, and the `label_*` diagnostics.
- `rr_mixture.py` holds the stage-2 mixtures. Tests are `test_common.py` and `test_mixture.py`.
- The arms live in `within_group_sml/run.py` (`method()`, rules `MEAN`/`SML`/`EIG`/`SPLIT`/`DROP`/clip).

## What each candidate is

- **R0 (locked recipe, AUTO18 + spectral group count):**
  - **Inputs:** 18 signals: zp, raw p, and 16 answer-z telemetry channels.
  - **Ranking:** the L-SML score.
  - **Votes:** GAP votes, combined by majority vote within each group (`mean>0`).
  - **Count:** the cross-group `spectral_binary` posterior, with k = round(Σ), then top-k.
- **R1:** the channels pass a global rank→normal map before answer-z. Omri chose this as the representation.
- **C4 (frozen, the leading candidate):**
  - **Groups and vote:** the same groups and the same within-group majority/mean.
  - **One spectral fit across groups feeds both sides:**
    - Ranking = Σ_k w_k·(standardized group mean), with w_k = ½[logit ψ_k + logit η_k] (Parisi 2014).
    - Count = the posterior of the same fit.
  - The point is that fusion and the error-count estimate come from one estimator.

## Results so far, per cell

Always report per cell, in the order Qwen-7B / Qwen-72B / PURE / RLHFlow.

| Comparison | PRMBench | Socratic |
|---|---|---|
| R1 − R0 | +0.27 / +0.40 / −0.11 / +0.08 | not run (no raw channels) |
| C4 − R1 | +0.19 / +0.48 / +0.47 / +0.96 (72B and PURE were unseen; CI > 0) | C4 − recipe, R0 representation: +3.56 / −0.01 / +1.84 / +0.88 |
| C5 − C4 (within-group SML + MAP bias, overcounts) | −1.60 / −1.50 / −0.11 / −0.85 | −1.79 / +0.29 / +0.27 / +0.23 |
| C6 − C4 (first-eigenvector weights, threshold 0, R1) | −0.76 / −0.96 / −0.03 / −0.26 | −0.98 / +0.39 / −0.11 / −4.32 |
| C7 − C4 (split failing groups into singletons, R1) | −1.09 / −0.95 / −0.03 / −15.47 | −0.38 / +0.39 / −0.11 / −8.57 |
| C8 − C4 (clip negative weights to 0, R1) | −0.72 / −0.37 / −0.03 / +0.01 | −1.44 / +0.39 / −0.11 / −22.15 |
| C9 − C4 (drop failing groups, never the PRM's group, R1) | −0.49 / −0.37 / −0.03 / −0.44 | +0.25 / +0.39 / −0.11 / −9.36 |

Stage 1 also tested R2 (centering) and R3 (one PRM view). Stage 2 tested one-posterior mixtures. All were negative or mixed (Steps 495–496).

**Why C6 to C9 move.** In genuine groups the eigenvector is almost equal-weight (cosine .95–1.00). Differences come from two places:
- **Ties in even-sized groups.** 100% of the changed steps were majority ties.
- **One leftover group per cell of weak, uncorrelated "change" channels.** These are energy_innovation, top15_turnover and top50_js, plus dominant_freq16 or bocpd_p0 in some cells.
  - **No rank-1 structure:** the group's vote correlations run from −.26 to .48.
  - **Mixed-sign eigenvector:** for example, Qwen-7B gives [0.47, −0.20, 0.60, −0.13, −0.03].

**Theory point from Steps 500–501:**
- **Under Jaffe 2016:** members are better than random and conditionally independent given α_k. Then every within-group covariance is positive and every eigenvector entry is positive.
- **What a negative entry means:** in an oriented group, it is evidence that the group has no common α_k, not a valid weight.
- **Why splitting fails:** if the group is split into singletons, the violation moves to the cross-group layer. Weak singletons get negative weights, cross-group prevalence jumps to .31–.62, and the PRM group's weight collapses (1.87 → 0.06 on PRMBench RLHFlow, R0).
- **Socratic RLHFlow:** this collapse is in the cross-group fit. It persists after C9 removes the leftover group: flags/errors 1.97, and one group was dropped on an entry of only −0.011.

## Update 2026-11-08 (Step 518): external check on R1

- **Representation.** Omri approved R1 on every benchmark with the same recipe id. RECIPE.md has the dated note.
- **Raw inputs.** The Socratic and Hard2Verify raw bank files are in
  `$COLLECTION_DATA/c4u_r1_external_inputs_v1/`. They passed the input checks in commit 5ac998f4.
- **Result** (`results/rigorous_recipe_v1/c4u_external_v1/SUMMARY_HE.md`):
  - **Hard2Verify:** no transfer. C4.U is below AUTO and TELE16 in 4/4 cells, significant only on RLHFlow.
  - **Why:** the ranking is level, but the posterior count under-estimates the error rate (.18 vs .40).
  - **PRMBench:** C4.U is best in the PRISM and CROP protocols.
  - **Socratic on R1:** mixed.
- **Still open:**
  - a count whose prevalence tracks the true rate (a new recipe id);
  - untouched confirmation data.

## Update 2026-11-07 (Step 514): C4.U frozen, replaces C10

After the refit bootstrap (Step 513) the pre-declared rule adopted C4.U: C4 orientation, with Parisi |u| weights for
both the group score and the group vote. **Omri froze it as `C4U-parisi-within-jaffe-cross-v1`.** It is the carried
recipe from now on; C10 below is a record.
- **Spec:** `results/rigorous_recipe_v1/frozen_c4u/RECIPE.md`.
- **Code:** `frozen_c4u/c4u.py`.
- **Drift check:** `frozen_c4u/freeze.py` exits 1 on any change.

Any change to the recipe gets a new recipe id. Next: untouched confirmation data.

## Update 2026-11-04 (Step 502): C10 adopted

An independent rigor-first review found the C6-C9 "non-rank-one" groups were mostly sign errors from the circular
orientation rule sign(corr(x_j, s)). C10 (one change vs C4 with min k = 0) takes each member's sign, in groups of
>= 3, from the group's continuous rank-one fit: failing groups 10 -> 2. **Omri adopted C10 as the carry (replaces C4).**
Code: `results/rigorous_recipe_v1/orientation_c10/run.py` (`method_c10`); summary `orientation_c10/SUMMARY_HE.md`.
The decision below is closed and kept as a record. Next candidates, in the reviewer's order: the cross-group layer
(its rank-one residual rises after C10; group signs from the cross fit anchored at the PRM, overidentification),
equal vs spectral cross weights inside C10, then the GAP / answer-level prevalence model before stages 3-4.

## Open decision (closed by Step 502; record)

Either lock C4, or continue the C9 line. The recommendation given was to **lock C4** unless one of the items below, run in this order, changes the picture.

1. **C4 + drop.** Use equal within-group weights and drop the failing group. This separates the effect of removal from the effect of tie-breaking in even groups. It is cheap.
2. **A robust rank-1 test** instead of the sign of one entry. Either use the share of off-diagonal covariance explained by u·uᵀ, or bootstrap over answers and drop only when an entry is negative in most resamples. Label-free.
3. **Shrink u toward equal weights:** u = λ·u_eig + (1−λ)·1, with λ taken from the bootstrap stability of u.
4. **Investigate Socratic RLHFlow separately**, as a cross-group-fit problem rather than a within-group one.

## Remaining plan after that decision

- Socratic with R1 once its raw channels arrive from Omri's other computer. **Ask before downloading anything.** Until then, Socratic runs in R0 only.
- Inside C4: spectral cross weights versus equal cross weights.
- Open rigor items: the AND-tie convention in even groups, GAP votes being invariant to per-answer affine maps, a K 1-SE rule, and orienting channels by their correlation with s (circular).
- Stage 3 (Markov via lagged moments) and stage 4 (decision rule).
- Then validation, using the PRISM / CROP / SLIDER protocols.
- Omri has not dropped HMM. It should enter the estimation, not run as a post-hoc fill.

## Fixed constraints (Omri's instructions)

- **Min k = 0** in every arm, so a clean answer is possible.
- **Two-member groups keep the C4 rule (mean / majority).** SML is undefined for two members.
- **The same rule on the ranking side and the count side.** Consistency matters more than small score gains, and Omri may accept a lower score for rigor. No pre-set gates; decide by judgment.
- **One PRM per cell.** Nothing is fitted or pooled across PRMs.
- **The spectral estimator (Jaffe 2015), not DS-EM.** DS-EM appears only as a labelled reference.
- **No prior-knowledge arms**, such as a protected voter or a hand-picked subset.
- **Labels are for evaluation and labelled diagnostics only.**
- **Paired bootstrap:** `E.boot_weights`, 2000 draws. On Socratic, group by source problem (`u.split(':')[-1]`).
- **One change per arm.** Omri objected when C5 bundled three changes. When he asks for a change, implement exactly that change and say what else, if anything, differs.
- **Every stage ends with:**
  - charts (PNG, `git add -f`) and tables;
  - a careful statement of what changed relative to the previous version and the recipe;
  - a HISTORY.md step and a PROGRESS.md entry;
  - a commit plus an annotated tag. Then stop and present to Omri.
- **HISTORY.md and PROGRESS.md use CRLF.** Write them with Python using real `'\r\n'`. After appending, check `git diff --stat`: only the appended lines should change.
- **4 PRMs score the same answers and labels.** They are correlated evidence, not 4 independent replications. Development data is not confirmation.

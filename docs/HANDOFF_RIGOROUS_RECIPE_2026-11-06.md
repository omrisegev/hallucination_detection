# Handoff prompt: rigorous recipe, stage 3 (Markov) and stage 4 (decision rule) on two carries, C10 and C13

Paste everything below the line into the next session's first message.

---

You are continuing the **rigorous recipe** plan for Omri's thesis.

**The task:** label-free step-level error localization, with one PRM per cell.

**The goal of this line:** an algorithm whose every step is justified by the papers it cites, so it can be published. Those papers are Parisi 2014, Jaffe 2015 and Jaffe 2016, plus spectral HMMs (Hsu-Kakade-Zhang 2012, Anandkumar et al. 2014).
- **What counts as success:** the score is evidence, but it is not the only criterion. Omri may adopt a lower-scoring change if it is better founded.
- **How decisions are made:** there are no pre-set pass/fail gates. Every stage ends with charts and tables, and Omri decides by judgment.

**The metric:** the official PRMScore = 50·(F1_err + F1_valid).
- **PRMBench is primary:** 6,969 answers, true step error rate .158.
- **Socratic is the transfer / overfitting check:** true rate .343.
- **Order:** always report per cell, in the order Qwen-7B / Qwen-72B / PURE / RLHFlow.

**Talking to Omri:** in **Hebrew**, plain language first. Follow CLAUDE.md "Communication style": one plain sentence, the key number and what is good or bad for it, and what to do next.

## Where you work

- **Worktree:** `/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe`
- **Branch:** `claude/rigorous-recipe-2026-11-04`. HEAD is the commit after `13f81fbf` (tag `rigorous-group-gap-vote`) that names C13, unless later commits exist; check `git log`.
- **Python:** `/Users/osegev/Desktop/hallucination_detection/.venv/bin/python`. System `python3` has no numpy.
- **Data:** `COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data`.
- **Files to leave alone:**
  - `spectral_utils/fusion_utils.py` shows as modified only through CRLF; never commit it.
  - `domfreq_replacement/inputs_three*/` (npz) is untracked on purpose.
- **Pushing is blocked by DLP** and needs IT. Do not try to get around it.

## Read first, in order

1. `docs/experiments/RIGOROUS_RECIPE_PLAN_2026-11-04_HE.md`: the approved plan. Stages 3 and 4 are described there; the refinements below take precedence.
2. `results/theory_audit_2026-11-04/SUMMARY_HE.md`: the three-agent audit that started this line. Its Markov row is the basis for stage 3.
3. `results/rigorous_recipe_v1/review_after_stage2/SUMMARY_HE.md`: each audit issue mapped to what was tried.
4. `results/rigorous_recipe_v1/orientation_c10/SUMMARY_HE.md` and `run.py:method_c10`: **C10, carry 1.**
   `results/rigorous_recipe_v1/group_gap_vote/SUMMARY_HE.md` and `run.py:method(c, X, ab, 'GV')`: **C13, carry 2** (Step 508).
5. `results/rigorous_recipe_v1/global_votes_c12/NEGATIVE_RESULT.md`: why GAP stays.
6. `results/rigorous_recipe_v1/domfreq_replacement/SUMMARY_HE.md`: Steps 506–507, including the label-switch collapse.
7. HISTORY.md Steps 495–508, and the top of PROGRESS.md.
8. `docs/experiments/C10_CONTEXT_FOR_FEATURE_SEARCH_2026-11-05.md`: a compact description of C10 with its code, the clearest one-page spec.

## The two carries, C10 and C13 (do not change them)

**Omri, 2026-11-06:** carry both into stages 3–4, and run every stage-3 and stage-4 arm on both. C13 is better founded, but it loses on PRMScore under the current count.

**C10, step by step:**
1. **Inputs:** 18 columns: zPRM, rawPRM (absolute vote p > .5), and 16 telemetry channels.
   - **PRMBench uses R1:** answer-z of a global rank→normal map.
   - **Socratic uses R0:** answer-z, because its raw channels are missing.
2. **Groups:** an L-SML partition (Jaffe 2016).
3. **Orientation:** each column is oriented by sign corr(x, s).
4. **Member signs in groups of 3 or more:** taken from the group's own continuous rank-one fit (Parisi 2014). This is the C10 change.
5. **Votes:** GAP votes per channel; majority within each group, where a tie counts as −1, i.e. AND in pairs.
6. **Cross-group fit:** one spectral fit across groups (Jaffe 2015).
7. **Ranking:** Σ_k w_k·(standardized group mean), with w_k = ½(logit ψ_k + logit η_k).
8. **Count:** k_a = round(Σ posterior), **min k = 0**; then top-k.

**C13 = C10 with one change: step 5's group vote is GAP on the group's own continuous score**, the same standardized group mean that step 7 ranks with. It replaces the majority of member votes.
- **What follows:** the vote side and the ranking side use one group score, and there is no tie convention.
- **What it costs:** the votes feed step 6, so ψ, η and the ranking weights change too.
- **Labelled diagnostic:** Youden J of the group vote rises in 58 of 66 groups.
- **Why it loses PRMScore:** the vote rate rises from .12–.15 to about .20, and step 8's count follows it.
- **Code:** `group_gap_vote/run.py:method(c, X, ab, 'GV')`, with C10 parity asserted in the same script (arm `'C10'`).

**Results.** Sources: `orientation_c10/RESULTS.json`, `group_gap_vote/RESULTS.json`, `global_votes_c12/NEGATIVE_RESULT.md`.

| | PRMBench R1 | Socratic R0 |
|---|---|---|
| C10 PRMScore | 71.47 / 73.06 / 69.93 / 67.20 | 72.69 / 60.14 / 67.38 / 55.87 |
| C10 within-AUC | .843 / .855 / .818 / .782 | .828 / .658 / .749 / .591 |
| C10 estimated prevalence (true .158 / .343) | .183 / .165 / .167 / .125 | .349 / .229 / .234 / .118 |
| C13 PRMScore | 70.94 / 71.39 / 69.52 / 65.70 | 69.08 / 59.87 / 67.21 / 42.64 (RLHFlow label switch) |
| C13 within-AUC | .844 / .853 / .821 / .778 | .772 / .642 / .730 / .456 |
| C13 estimated prevalence | .211 / .213 / .198 / .221 | .347 / .260 / .223 / .614 |
| AUTO+GAP, the advisors' reference | 69.87 / 70.18 / 69.06 / 65.92 | 65.48 / 60.41 / 63.45 / 57.66 |

## Decisions that stay, even though they are not optimal

Omri, 2026-11-06: proceed to the next plan stage with C10 (and C13, below), before investigating the problematic features. Choices we could not beat stay as declared conventions. **Do not reopen them** unless Omri asks:
- **GAP votes per feature.** C12 (Step 503) and the threshold study (Step 504) lost, as did continuous replacements under thresholds (Step 506).
  - **The known theoretical cost:** the per-answer quota biases prevalence toward the GAP flag rate, and it induces negative within-answer dependence. State it as a declared limitation.
- **R1 representation with per-answer z.** Centering (R2) and one PRM view (R3) were tested and rejected (Steps 495–496).
- **The PRM pair {zPRM, rawPRM} and the AND tie in even groups,** as a declared convention.
- **The 18-column bank,** including dominant_freq16 and the weak "change" group (Steps 505–507).
- **Within-group mean as the group score** in both carries. C5–C9 were rejected (Steps 498–501, 507).
  - **The group vote is the one difference between the carries:** the majority of member votes in C10, GAP on the group score in C13.
  - **A dropped variant:** the alternative "rank from C10, count from a second fit on C13's votes" was discussed and dropped by Omri on 2026-11-06. It would break the one-estimator principle; do not run it.
- **Negative cross weights are allowed.** C11 was dropped; in Omri's words: "I don't see the problem".
- **Spectral estimator, not DS-EM.** DS-EM appears only as a labelled reference.
- **min k = 0 everywhere.**

## Fixed constraints

- **One PRM per cell:** nothing is fitted or pooled across PRMs.
- **No prior-knowledge arms**, such as a protected voter or a hand-picked subset.
- **Labels only score**, and they are used in diagnostics marked "labelled diagnostic" that never select anything.
- **One change per arm.** When Omri asks for a change, implement exactly that change and say what else, if anything, differs.
- **Same rule on the ranking side and the count side.**
- **Statistics:** paired bootstrap, `E.boot_weights`, 2,000 draws; on Socratic, grouped by source problem.
- **Parity:** every new script asserts that C10 and C13 are reproduced exactly, against `orientation_c10/RESULTS.json` and `group_gap_vote/RESULTS.json` (arm `GV`).
- **Compute:** no GPU, no new inference. Ask before downloading anything.
- **Every stage ends with:**
  - charts (PNG, `git add -f`) and tables;
  - `SUMMARY_HE.md` (what changed, the math justification, what was not tested);
  - `NEGATIVE_RESULT.md` if the stage lost;
  - a HISTORY.md step and a PROGRESS.md entry, both **CRLF**, written via Python with real `\r\n`, then a check of `git diff --stat`;
  - a commit plus an annotated tag.
  - **Then stop and present to Omri.**
- **On the evidence:** the 4 PRMs score the same answers, so they are correlated evidence, not 4 replications. All of this is development data; about 10 arms have now been compared on the same PRMBench data.

## Questions to ask Omri at the start (one message, before code)

1. **Stage order.** The plan says stage 3 then stage 4. The first reviewer suggested doing 4 first, because a plug-in threshold needs a calibrated posterior, and C10's posterior is biased by GAP. My recommendation: stage 3 first, as Omri asked, and include a posterior calibration diagnostic in 3.0.
2. **Stage 4 arm (c), max(1).** It conflicts with the fixed min k = 0. Should it appear only as a labelled "declared benchmark prior" reference, or be dropped?
3. **Which data will be the untouched confirmation set** at the end of the line? This was never answered.

## Stage 3: Markov inside the estimation

**Theory, stated so the tests follow from it:**
- **The model:** inside an answer, the error indicator y_t is a 2-state chain with a = P(err | prev err), b = P(err | prev ok) and λ = a − b. Group votes are conditionally independent given y_t, both across groups and across steps.
- **What follows for ±1 votes and any groups k, l, including k = l at different steps:**
  - Cov(v_k,t, v_l,t+L) = δ_k δ_l (1 − b̄²) λ^L, where δ comes from the C10 cross fit and b̄ = 2π − 1.
  - Hence C_L = λ^L · C_0^off. Both are rank one with the **same** u.
- **What this means for the count:** marginal (same-step) moments are unchanged by the chain, so C10's prevalence and count stay consistent. The HMM changes only the per-step posterior. The plan's softened-emission formula and the audit's lag moments refer to the same model.
- **Prior art:** Step 494, `results/hmm_fill_v1/`, fitted (a, b) by label-free EM post hoc on the old recipe.
  - HMM_COUNT changed nothing.
  - Smoothed ranking helped Socratic (Qwen-7B +3.19, PURE +1.34) and hurt PRMBench and RLHFlow.
  - Omri wants the HMM **inside the estimation**, not as a post-hoc fill.

**3.0 Diagnostics first** (label-free unless marked):
- **Lag profile:** for C10's group votes VG and for the continuous group scores, lags 1–4, within answers only.
- **Labelled diagnostic:** the true label lag profile and the true a, b. The theory audit has a = .42 on PRMBench Qwen-7B.
- **Rank-one checks:** the share of C_1 explained by λ·u uᵀ, and the validity test C_2 ≈ λ̂ C_1 per cell.
- **Calibration diagnostic (labelled):** the reliability curve of each carry's posterior. It feeds stage 4.
- **Run everything on both carries.** C13's group votes have a higher vote rate and no ties, so its lag profile can differ from C10's. Report both side by side.
- **Scripts to reuse:**
  - agent C's `results/theory_audit_2026-11-04/scripts/agentC/lagmom.py` and `lagglob.py`;
  - `global_votes_c12/answer_prev.py:cross_step_cov`.

**3.1 The known artifact, and a label-free correction.**
- **The problem:** GAP's per-answer quota and per-answer z both force negative within-answer covariance. On Socratic the audit saw strong negative correlation at lags 2–4, and the transition estimate was biased (a = .56 with GAP against .42 true).
- **The fix to test:** a **within-answer permutation null.** Shuffle step order inside each answer and recompute C_L. This keeps the quota and the centering but destroys the chain, so it measures the artifact. Then estimate λ from C_L − C_L^perm.
- **First check it on simulation:** agent B's `scripts/agentB/sim.py`, extended with a Markov chain, GAP votes and per-answer z. Known a and b must be recovered, with the plain estimate as the comparison.
- **New unit test:** for the λ estimator, as the plan requires.

**3.2 The estimator inside each carry.**
- **Formulas:** λ̂ from lag 1, rank-one with C10's u (an off-diagonal-only version too). Then b = π(1 − λ), a = b + λ, and π₁ from first-step moments.
- **The posterior:** `results/hmm_fill_v1/hmm.py:forward_backward(le1, le0, off, pi, a, b)` with the carry's own group-vote emissions (it has tests, `test_hmm.py`).
- **Arms, one change each:**
  1. emissions as in the carry (τ = 1);
  2. emissions softened by τ = 1/K_eff from the C_0 residual, as in the plan.
- **Readouts, one change each:**
  - (i) the count from Σq, ranking unchanged;
  - (ii) the ranking by q, count unchanged.

**3.3 Report per cell:**
- **Validity:** whether the test passes. Omri decides by judgment whether to switch the HMM on only where the model is valid.
- **References:** each carry itself, the Step 494 EM-HMM as context, and pure step position as a labelled simple control.
- **Why the position control matters:** PROGRESS ("Open (Omri)") records that position alone beats C10's ranking on Socratic Qwen-72B and RLHFlow, with within-AUC .731 against C10's .658 / .591. So any temporal method must show it adds more than position.

## Stage 4: the decision rule

**The background:** PRMScore is computed from pooled counts, so the Bayes-optimal rule for a calibrated posterior is one global threshold on it (Lipton 2014). The arms:
- **(a)** each carry's top-k(round Σq) per answer, the current rule.
- **(b1)** a global plug-in threshold on the posterior, maximizing expected PRMScore with q as soft truth: `results/count_calibration_v1/calib.py:plug_in(p, f)`.
  - **Known issue:** with K groups the binary posterior takes at most 2^K values. This made "full binary L-SML" too coarse (review_after_stage2, design A).
- **(b2)** the same threshold on a label-free isotonic projection of the posterior onto the carry's ranking, as the reviewer suggested. It keeps the fine ranking and the posterior's scale, and keeps both sides consistent.
- **(c)** max(1), only if Omri keeps it (question 2).

**Run on:** C10 and C13, and on stage 3's posterior if adopted.

**The key comparison for C13:** its votes are better, but they lose under (a) only because the count follows the vote rate. So (b1)/(b2) is where C13 can turn into a gain. Report C13 − C10 under each rule.

**Report:** flags per error, the zero-flag answer share, the count calibration (labelled), and the reliability curves.

**One open point:** the theory audit noted that 9.3% of Socratic answers have more errors than GAP's ceil(n/2) cap. Report how stage 4 changes that.

## After stages 3–4 (end of the line, in this order)

1. **Equal vs spectral cross weights inside the final candidate.** Omri, 2026-11-04: "at the end, at specific points" only.
2. **A refitting bootstrap for the final candidate.** It refits groups, signs and weights. Today's CIs cover evaluation noise only, so they are too narrow.
3. **A new recipe id.** Then validation: untouched data (question 3), and the PRISM / CROP / SLIDER protocols. Socratic R1 is added once its raw channels arrive; ask before downloading.

## Deferred: do NOT do these now unless Omri asks

- **A label-switch guard in the cross fit.** Omri said "not now" on 2026-11-06.
  - **Why it matters:** one column swap on Socratic RLHFlow pushed the estimated prevalence to .888 and PRMScore from 55.87 to 32.04 (Step 506). C9 earlier collapsed there too.
  - **What to do meanwhile:** if stage 3 or 4 triggers a collapse (prevalence > .5, or the PRM group's weight < 0), report it, don't patch it.
- **Feature work:**
  - the weak change group / dominant_freq16;
  - a label-free channel-admission rule;
  - Omri's 2026-09-27 idea of removing 2–3 level-family channels;
  - the other computer's feature search. The context doc is committed in `docs/experiments/`. Candidates must pass within-answer ties, the same sign in all 8 cells, and the same new group in all 8 cells.
- **C12's reopen conditions:** a per-channel 1-D split, a continuous step factor, or an answer-effect model.
- **Grouping validity** (a within-group residual or a 1-SE rule on K), and the weight correction v/(1 − v²).
- **Housekeeping:** `threshold_study/C_selfsup_continuous/cache` (431 MB, labels inside) is scratch. It is never committed and can be deleted with Omri's OK.

## Known fragilities to watch in every table (C10 unless marked)

- **Socratic RLHFlow is the fragile cell:** a weak baseline of 55.87, and collapses there under C7, C8, C9, and C10 with JS_sent32.
- **The cross-group rank-one residual rose after C10** in every changed cell (Socratic Qwen-7B .054 → .263). Socratic RLHFlow has the highest residual (.331).
- **Two groups fail only in the GAP vote layer:** Socratic Qwen-7B group 0 and Socratic RLHFlow group 2.
- **C13 label-switches on Socratic RLHFlow:** prevalence .614, three negative cross weights, PRMScore 42.64. This is the same open weakness.
- **The count is biased toward the GAP flag rate:** it overcounts on PRMBench Qwen-7B and undercounts on Socratic Qwen-72B, PURE and RLHFlow.

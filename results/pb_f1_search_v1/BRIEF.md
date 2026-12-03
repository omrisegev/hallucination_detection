# Shared brief: raise ProcessBench F1 of the current method without hurting PRMBench (2026-11-22)

Five agents (P1-P5) work in parallel, one direction each. This file is shared. Your direction is at the end.

## Goal
Raise the official ProcessBench (PB) F1 of the current label-free method, **Rule C**, on the PB dev side, without
lowering PRMBench PRMScore on the PRMBench dev side.

Stay inside the current method family:
- the same 16 telemetry channels of one standalone model;
- two heads:
  - head 1: the within-answer L-SML step score s0 plus GAP candidates;
  - head 2: the global step score sg, an L-SML score over dataset-level RankGauss channels;
- parameters chosen by the synthetic pseudo-benchmark (V3/V4 corruptions), never by labels.

## The current method: Rule C (frozen 2026-11-19)
- **Head 1.** s0 is the L-SML step score of the R0 per-answer z channels. f0 are the GAP flags: within each answer,
  sort s0 and cut at the largest gap, with a cap of ceil(n/2) flags. There is always at least one flag.
- **Head 2.** sg = RankGauss(dev pool) @ Wg (AnswerModel), oriented so that higher = more suspicious. In `load_dev` it
  is returned as `sgC`.
- **Rule.** Keep a GAP flag only where sg > tau. An answer with no surviving flag predicts "no error" (-1). Otherwise
  the prediction is the earliest surviving flag.
- **tau** = the (1 - beta) quantile of sg over the GAP-flagged pseudo-clean steps of the matched-prefix
  pseudo-benchmark: parent prefix 0..k vs child prefix 0..k, V3 and V4 pairs. beta maximizes the PB-style
  pseudo-metric, and is chosen per benchmark by the same procedure:
  - PB: beta .51, tau 1.402;
  - PRMBench: beta .46, tau 2.035.
- **Where it lives:**
  - code: `agentS2/pseudo.py`; description: `agentS2/FROZEN.md`;
  - the dev flags, which are your paired reference: `agentS2/out/RULES_<bench>.npz`, key `flagsC`;
  - dev evaluation: `agentS2/out/EVAL.json` and `SUPP.json`.
  - Do not modify agentS2.

Dev results (1,695 PB answers / 1,423 question groups; 3,499 PRMBench answers / 354 groups):

| arm | PB F1 [95% CI] | PB err-acc | PB clean-acc | 0-flag share | PRMBench PRMScore |
|---|---|---|---|---|---|
| **Rule C** | **43.64 [40.58, 46.49]** | 34.38 | 60.38 | .326 | **68.91 [68.01, 69.90]** |
| no gate (GAP everywhere) | 0 | 38.23 | 0 | 0 | 68.33 |
| label-free pi-hat answer gate by sC | 40.98 | 28.27 | 75.63 | .420 | 65.81 |
| oracle correctness gate + GAP (labels) | 54.82 | | | | 68.93 |

PB F1 is the harmonic mean of accuracy on erroneous answers (exact first-error step) and accuracy on clean answers
(predicting -1), averaged over the 4 subsets. The PB test side was used once on 2026-11-19 (F1 43.34). It is not in
this workspace.

## Where the headroom is
These are dev diagnostics that were already computed with labels. Use them to aim; do not recompute them to tune.
- **One global tau is already near its real optimum.** The best single tau on dev labels gives PB 44.09 (beta .46)
  and PRMBench 69.19 (beta .51). Re-tuning one global threshold cannot add much. Gains must come from:
  - a better head-2 separation;
  - a better rule structure;
  - a better location.
- **Perfect "no error" decisions with GAP's location give PB 54.8.**
  - GAP's earliest flag hits the exact first error in 38.2% of erroneous PB dev answers. Rule C's 34.4 means the step
    filter costs about 4 points on erroneous answers.
  - PRMBench: the first flag is the first error in 47.7% of wrong answers; some flag hits an error in 77.4%.
- **The pseudo-benchmark is noisy.**
  - 48% of pseudo-clean prefixes contain a real error of the parent (PB 48%, PRMBench 49%).
  - Keeping only pairs whose parent's first GAP flag is after k cuts this to 33% (PB) and 16% (PRMBench).
  - V4 removes the parent's own error at k in 9% (PB) and 20% (PRMBench) of pairs.
- **Size curve** (descriptive, `results/ssl_step_threshold_v1/out/SIZE_CURVE.json` in the repo):
  - PB: V3-only pairs set tau as well as all pairs; V4-only fails.
  - PRMBench: V4-only works; V3-only fails.
  - PB needs about 400 pairs.
- **Head-2-only ablation** (descriptive): without head 1, PB ties but PRMBench loses about 2 points (the false-flag
  rate on correct steps goes 7.6 -> 14.8). Head 1 gives step precision; head 2 gives the "no error" decision.
- **Head 2 carries real information:** randomly removing flags at Rule C's share gives PB 25.0, against 43.6.
- **SSL line** (`hd/results/ssl_one_experiment_v1/analysis_v1/SUMMARY_2026-11-19.md`):
  - real first errors are a jump on all channels; later errors are a raised level;
  - V4 is the only first-error-like fake;
  - the error-type directions nearly coincide.

## What already failed (do not repeat)
- Everything under "What already failed" in `prior/SS_BRIEF_2026-11-19.md`.
- The other rules of the 2026-11-19 search (`prior/agentS*/FROZEN.md`, `RESULT.json`, `REPORT.md`):
  - positional conformal / Bonferroni gates (S1);
  - cross-view agreement with a copula null (S3);
  - self-generated nulls and time reversal (S4);
  - the spectral posterior expected-metric operating point (S5);
  - answer-score gates A and B from the pseudo-benchmark (S2).
  - Rule C was S2's variant C.

## Data and harness (dev only)
- Workspace:
  `WS=/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws`
- Python: `/Users/osegev/Desktop/hallucination_detection/.venv/bin/python` (numpy, scipy and sklearn are available).
  Run from `$WS` with `HD_ROOT=$WS/hd`.
- Loader:

  ```python
  sys.path.insert(0, f'{WS}/agentX1'); from common import load_dev, RA, L, S, D
  B = load_dev('processbench', draws=2000)   # or 'prmbench'
  ```

  It returns a dict with these keys:
  - `Cd`: the dev pool (`Cd.off` = answer offsets into the step arrays; `Cd.sub` = PB subset; `Cd.pos` = step
    position);
  - `rawC`: the 16 raw channels per step (11 token-readout + 5 step channels);
  - `X0`: the R0 columns; `s0`: head 1; `f0`: GAP flags;
  - `sC`: the answer score; `FC`: the 17 answer features; `sgC`: head 2 on the real dev steps;
  - `AM`: the AnswerModel;
  - `bd`: the group bootstrap (`bd.W` draws, row 0 = point estimate); `gid`: the group of each answer;
  - `n`: the number of steps per answer.
- **Synthetic data:** `W/steps/STEPS_<bench>_{V3,V4}.npz` and `W/inputs/SIDECAR_<bench>_{V3,V4}.jsonl` (dev parents
  only):
  - V3: the last number of step k edited by ±1;
  - V4: step k replaced by a step from another answer to the same question.
  - Reuse `agentS2/pseudo.py` to build and score the matched-prefix pairs with the frozen pipeline. Do not
    reimplement it.
- **Metrics:**
  - `RA.score_flags(Cd, flags_bool_per_step, bd.W, gid)` gives PB F1 / SLA / err_acc / clean_acc, or PRMScore, with
    `'_boot'` draws.
  - The paired difference is `RA.diff_ci(m_new, m_ref, key)`.
  - Also report per-subset PB F1 (subsets from `Cd.sub`).
- **Parity, run it first:**
  - scoring `flagsC` from `agentS2/out/RULES_<bench>.npz` must give PB F1 43.6362 and PRMBench 68.9099;
  - `f0` must give PRMBench 68.3277.
  - Otherwise stop and report.
- **The test side's labels are masked in this workspace.** Do not read any other copy of the data (the repo's
  `results/`, other scratchpad workspaces). Reading repo docs and code is fine.

## Rules (non-negotiable)
1. **Dev only, labels last.** The labels (`Cd.lab`, `Cd.err`, `Cd.y_ans`, `wrong_step`, `clean_step`, `keep`, `cls`)
   are for the final evaluation of pre-declared variants only. Before any code of yours reads a label, write
   `agentP<k>/FROZEN.md` with:
   - the exact rule(s), at most 3 variants;
   - how every parameter is chosen without labels;
   - the time.

   No changes after that. Label-free exploration is unlimited: pseudo-benchmark metrics, unlabeled distributions,
   synthetic pairs.
2. **Same procedure on both benchmarks.** Every parameter is chosen label-free, per benchmark, by the same procedure,
   in practice the synthetic pseudo-benchmark. No benchmark-specific hand choices. A label-free criterion may pick
   different settings per benchmark.
3. **Stay in the family.**
   - Allowed: the same 16 channels, L-SML-type label-free fusion, GAP-type within-answer localization, head-2-type
     global scores, the synthetic pseudo-benchmark.
   - Not allowed: a PRM, a supervised classifier, new model inference, a GPU, cross-answer agreement, Best-of-N,
     using other answers to the same question as evidence.
   - Answer length, step position and the PB subset name are metadata. They are allowed, but declare their use.
4. **Write only inside `$WS/agentP<k>/`.**
   - Do not read the other agentP folders while you work.
   - Do not modify `agentS2`, `agentX*`, `code`, `hd` or `W`.
   - Do not write to the git repo.
5. **Report** in `agentP<k>/out/RESULT.json` and `agentP<k>/out/REPORT.md`. For each variant give:
   - PB dev F1, per-subset F1, err-acc, clean-acc and the 0-flag share;
   - PRMBench dev PRMScore;
   - paired differences vs Rule C (95% group-bootstrap CI and the Bonferroni 98.33% CI over your 3 variants), and vs
     no gate.

   Also report:
   - how many label-free designs you explored;
   - what the self-supervision signal was, and why it should transfer to real errors;
   - the compute time.
6. **Pre-declared success.** A variant is "promising" if:
   - PB dev F1 minus Rule C has a 95% CI lower bound above 0; and
   - PRMBench dev PRMScore minus Rule C is at least -0.20, with a 95% CI upper bound above 0.

   Report every variant. A negative result is a fine outcome.
7. **Compute.** Keep compute under about 45 minutes; run long jobs in the background. Four other agents share this
   Mac, so run at most two heavy processes at a time.
8. **When stuck, stop.** If parity fails, or you need anything outside these rules, stop and report instead of
   improvising.

## Directions (one per agent)

**P1 - Location: which step to report.** Rule C reports the earliest surviving GAP flag. Raise accuracy on erroneous
answers, changing the open/closed decision of each answer as little as possible.
- Candidate readouts:
  - the earliest step with sg > tau (first crossing of head 2), even when it is not a GAP flag;
  - the max-sg surviving flag;
  - the onset of the run that leads to the maximum;
  - jump / onset statistics as a tie-break (sg_t minus the running mean of earlier steps, CUSUM, running max);
  - backing off to an earlier step when the rise starts earlier.
- Self-supervision: full V3/V4 children have a known corrupted step k, and the child-minus-parent reaction localizes
  the corruption. Select readouts by the synthetic exact hit of k. Mind the parent's own earlier real errors, e.g.
  measure only where the parent has no GAP flag before k.
- Report the changes in err-acc and clean-acc separately.

**P2 - Threshold structure in head 2 (keep sg as is).** Replace the single global tau with a label-free family, chosen
by the same pseudo-benchmark:
- length-dependent tau: by #steps strata, or an extreme-value correction that keeps the per-answer chance of a
  spurious kept flag constant across n;
- position-dependent tau, by relative step position;
- PB-subset tau (metadata; PRMBench needs the same procedure on a label-free stratum such as length);
- hysteresis: an answer opens if max sg over its GAP flags > tau_hi, then flags with sg > tau_lo are kept.

Watch the pairs per stratum (PB needs about 400 pairs for a stable tau).

**P3 - Fusing the two heads, and the answer score, into the decision.** Replace "GAP flags ∩ sg > tau" with:
- (a) a label-free combination of head 1 and head 2 (L-SML / Parisi weights over the two as views, optionally with
  sC broadcast to steps), then GAP plus one threshold on the combined score;
- (b) answer-level aggregation of head 2 over the GAP candidates (max, top-2 mean, count above tau) for the
  open/close decision, with head 1 kept for the location;
- (c) AND / OR combinations of an sC answer gate with the step filter.

Calibrate everything with the pseudo-benchmark. Keep the location rule (earliest kept GAP flag) unless the
combination requires a change, so that effects stay attributable.

**P4 - The synthetic pseudo-benchmark itself.** Keep Rule C's structure (one tau per benchmark) and improve the
calibration source:
- reduce contamination:
  - the parent's first GAP flag after k, for the step gate (untested for C; S2's B was the answer gate);
  - lower-risk parents by a label-free score;
  - prefix choices;
- choose the V3/V4 mixture by a label-free criterion (e.g. realism of pseudo-wrong steps vs real high-sg steps, or
  agreement of V3-only and V4-only taus);
- weight the pseudo-metric (class balance; matching the official F1 structure);
- use full-answer pairs instead of prefixes.

For each design, report the gap between its synthetic optimum and the real dev optimum (the latter only after
FROZEN.md, as a diagnostic).

**P5 - Head-2 score construction.** Keep Rule C's structure and improve sg's separation:
- label-free weights for head 2: Parisi rank-one within L-SML groups and the Jaffe-2015 cross-group fit, as in the
  frozen C4.U recipe. Read `results/rigorous_recipe_v1/frozen_c4u/RECIPE.md` in the repo, but reimplement in your
  folder; never import or modify frozen code;
- normalization: dataset RankGauss (current) vs position- or length-conditional RankGauss;
- extra inputs derived from the same 16 channels (first differences / jump, running max);
- view splits (11 token channels vs 5 step channels).

Re-derive tau for every new sg with the frozen pseudo-benchmark procedure. Before freezing, measure head-2 quality
label-free on the synthetic pairs (child-vs-parent separation at k).

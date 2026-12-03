# agentP4 frozen variants: the synthetic pseudo-benchmark that sets Rule C's single tau

Frozen 2026-11-22 11:19 IST, BEFORE any code of agentP4 read a gold label of these variants. No change after this file.

## Label exposure before this file (honest record)
- Code: only `parity.py` read labels, through `RA.score_flags` of the two reference flag sets (Rule C `flagsC`, `f0`).
  Result PASS (PB 43.6362, PRMBench 68.9099, f0 68.3277; `out/PARITY.json`). Every other script (`build.py`,
  `design.py`, `explore1-3.py`, `candidates.py`) deletes the label attributes of the dev pool right after `load_dev`
  or reads only the label-free caches; none computes a labelled number.
- Knowledge: the brief states the single-tau real optimum (beta .46 PB / .51 PRMBench of Rule C's reference) and that
  V3-only works on PB and V4-only on PRMBench. While exploring, a label-free diagnostic printed the quartiles of Rule C's
  reference distribution; together with the brief's beta this lets one infer the real optimum tau roughly (PB about
  1.6-1.7, PRMBench about 1.8-1.9). I noticed this after the nested design below was set out in `PLAN.md` (11:11)
  and the candidate taus were computed (11:17). The variants were not changed after that inference; the selection
  rules below are the ones written in `PLAN.md` before any alternative tau was computed, with one clarification
  (marked "clarification") that I state openly.

## Fixed structure (all variants = Rule C's structure)
Head 1, head 2, GAP, the 16 channels, the frozen pipeline and the matched-prefix pairs are those of agentS2
(`pseudo.prefix_pool`, `pseudo.pipeline` imported, not reimplemented; harness check: `design.py` reproduces Rule C's
beta / tau / flags exactly). Real dev flags = f0 AND sg > tau, one tau per benchmark. Prediction = earliest kept flag,
-1 if none. tau grid of a design = (1 - beta) quantile of sg over the GAP-flagged pseudo-clean steps of the included
(resampled) pairs, beta = 0, .01, ..., 1; the pseudo-metric argmax is taken, ties -> largest beta.

## Self-supervision signal
Matched-prefix pairs (parent steps 0..k = pseudo-clean, child steps 0..k = pseudo-wrong, first error k) from the dev V3
(last number of step k +-1) and V4 (step k from another answer to the same question) children. PB 2,111 pairs, PRMBench
6,907. No real label enters; the parent texts are real dev answers.

## The three variants (nested; each adds one correction)
- **V1 BAG (variance).** Rule C's pseudo-benchmark unchanged. tau = median over B = 500 group-bootstrap draws (parent
  question groups resampled with replacement, `numpy.random.default_rng(20261122)`) of the pseudo-argmax tau of each
  draw (each draw rebuilds its own reference grid from its resampled pseudo-clean prefixes, as agentS2 `supp.py`).
  Why: the pseudo-argmax is noisy (label-free bootstrap: PB tau 95% range [1.35, 1.90], PRMBench [1.76, 2.23]); the
  median of bootstrap argmaxes is the standard variance-reducing estimator.
- **V2 BAG+LEN (length realism).** V1 plus pair weights that match the prefix-length distribution to the real dev
  #steps distribution: strata = real-n quintile edges (`np.quantile(n, [.2,.4,.6,.8])`, `searchsorted 'left'`),
  w = (real share of the stratum) / (pair share of the stratum), same weight for both members of a pair; the weights
  enter the pseudo-metric counts (the tau grid stays the unweighted reference of the included pairs). Metadata used:
  #steps per answer. ESS 1,287 (PB) / 3,822 (PRMBench).
  Label-free evidence (PLAN criterion L): within the pseudo-benchmark tau* rises with prefix length on both benchmarks
  (PB short 1.52 vs long 2.47; PRMBench 1.88 vs 2.70; about 2.7 bootstrap SDs), and the length effect persists inside
  the decontaminated keepB pairs (PRMBench 1.25 vs 2.94), while real answers are longer than the prefixes
  (PB 7.5 vs 4.9, PRMBench 13.6 vs 7.8 steps).
- **V3 BAG+LEN+OS (official structure).** V2 plus the pseudo-metric mirrors the official metric's units (PLAN
  principle 1). PB: the length strata are matched WITHIN each PB subset (the official F1 averages the 4 subsets; metadata
  used: subset name and #steps; ESS 1,144). PRMBench: PRMScore over the pseudo-wrong prefixes only (the official
  PRMScore pool excludes clean 'correct' answers, `ssl_data.py`), with V2's length weights.

Label-free outputs (`candidates.py`, `out/CANDIDATES_LABELFREE.json`; real dev flags in `out/RULES_<bench>.npz`):

| variant | PB tau | PB 0-flag share | PB kept GAP flags | PRMBench tau | PRMBench 0-flag share | PRMBench kept GAP flags |
|---|---|---|---|---|---|---|
| Rule C (reference) | 1.4024 | .326 | .577 | 2.0353 | .176 | .668 |
| V1 BAG | 1.5179 | .349 | .554 | 1.9778 | .168 | .679 |
| V2 BAG+LEN | 1.6772 | .377 | .524 | 2.5787 | .266 | .554 |
| V3 BAG+LEN+OS | 1.8646 | .420 | .486 | 1.1293 | .071 | .834 |

## Why other explored designs were not frozen (label-free reasons)
- Contamination filter keepB (parent's first GAP flag after k): PB keeps 372 pairs < 400 (PLAN criterion 4: ESS >= 400);
  length-matched keepB has ESS 107 on PB. Structural concern: filters on the pipeline's own scores (keepB, low parent
  sC) select quiet prefixes, so the pseudo-clean side becomes easier than a real clean answer (keepB tau .77 PB).
- Prefix extensions k+1, k+2, k+3 and full answers: classed as a different principle ("prefix choice": they change the
  pair content, add post-corruption steps and contamination), not as an implementation of length matching
  (clarification of the PLAN tie-break, which compares implementations of ONE principle by bootstrap SD; among the
  reweightings, global strata SD .227 < within-subset .245 on PB). Full answers: the matched-length check shows the
  pseudo-clean side equals the unlabeled real pool (implied wrong share about 0 in every stratum), i.e. it treats a
  mostly wrong pool as clean.
- V3-only / V4-only / mixtures: no label-free criterion that I could justify; the label-based answer is in the brief.

## Pre-declared evaluation (`eval.py`, written after this file; dev labels)
For Rule C, no gate (f0) and V1-V3, per benchmark, `load_dev(bench, draws=2000)` group bootstrap:
- PB: official average F1 with 95% CI, per-subset F1 (with CI), err-acc, clean-acc, SLA, 0-flag share.
- PRMBench: PRMScore with 95% CI, 0-flag share, flag rate.
- Paired differences vs Rule C and vs no gate: 95% CI and Bonferroni 98.33% CI (3 variants), `RA.diff_ci` draws.
- Promising (brief rule 6): PB F1 - Rule C 95% CI lower bound > 0 AND PRMBench - Rule C >= -0.20 with 95% CI upper > 0.
Post-evaluation diagnostics, LABEL-USING, rules unchanged: real dev metric curve over tau, the real optimum (on Rule C's
beta grid and on a fine tau grid) and, for every explored configuration (EXPLORE1-3 and the variants), the gap between
its pseudo-chosen tau and the real optimum (tau gap and metric regret); contamination of pseudo-clean prefixes by
prefix-length stratum and keepB.

## Hashes (sha256, first 16 hex)
build.py 21e50476f7517fb2; design.py b4c7dca683be6364; explore1.py f522b7492a005de2; explore2.py bbb6e7bc99e051cd;
explore3.py 531cab826b416fc8; candidates.py f54614a5c692caab; out/RULES_processbench.npz 3fbdf106f234c02b;
out/RULES_prmbench.npz 5085803a4f2fabe5; out/CANDIDATES_LABELFREE.json 409e57f73c29c192.
Flags (packbits sha256[:16]): PB V1 1215763a5ea942d0, V2 f785a1a4302e586d, V3 784aed7c15cb0858;
PRMBench V1 132b6de5412c6f14, V2 a3b1e18bd90dd89f, V3 b99568fe0b531d6b.

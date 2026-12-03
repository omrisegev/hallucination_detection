# agentP3 frozen rules: fusing the two heads (and the answer score) into the decision

Frozen 2026-11-22 11:40 IST (`date` right after the rules were computed: 11:38:51 IST), BEFORE any code of mine read a
gold label for these rules. Dev side only.

## Labels read so far
Only the brief's parity gate (`parity.py`: `RA.score_flags` of agentS2 `flagsC` and of `f0`; PASS, `out/PARITY.json`).
No exploration script (`e0`-`e17`, `rules.py`, `lf_boot.py`) touches `Cd.lab / err / y_ans / wrong_step / clean_step /
keep / cls`. Note: the shared `load_dev` internally runs `S.step_eval`, which computes label-based method-of-record
numbers (`ev0['SLA'/'F1'/'PRMScore'/'auc_channel']`); my code only reads `ev0['W']`. I read the brief's dev
diagnostics and agentS2's `EVAL.json` / `SUPP.json` (allowed for aiming); no parameter below was tuned on them.
Metadata used: the PB subset (uid prefix / `Cd.sub`) inside the PB-style pseudo-metric, as Rule C does; answer length
is not used by any frozen variant.

## Code and outputs frozen (sha256)
- `p3lib.py` c4c81f9e715f6750d2f703297a22a692ec2fd06fa1355c341208bb53d01daa4d
- `rules.py` 179e2b7817bffdcf70236c07cbfd72c7ffa9208c349d90287e1f274a7ed49f18
- `out/RULES_P3_processbench.npz` fd4e8ea5be3bc633cb10b50dc9932b3b47754bc2c86ee016d84b54c942eab154
- `out/RULES_P3_prmbench.npz` 99380c4bdcb8e7737d2e5cf1da259ca8943e4207fda5fd0f13e42e50258f5e4e
- `out/RULES_P3_LABELFREE.json` ed2d84f58608eb82a766b731c7b6a05dd3f99eb53c9ce35f7e3db545f59b7ec6
- Flag vectors (packbits sha256[:16]): PB V1 146b4e1e92453c48, V2 5ac21a2f8ebc7cb0, V3 cf77bd1f77d5cdd7;
  PRMB V1 6edd96bdf411eb4e, V2 e526b6ce37fa8e4e, V3 596b024e797714f8.

## Common pieces
- Head 1: s0 and its GAP flags f0 (unchanged). Head 2: sg = `sgC` (orientation +, as Rule C). GAP() = frozen `L.gap_flags`.
- Calibration source: the matched-prefix pseudo-benchmark of Rule C, rebuilt by calling agentS2 `pseudo.prefix_pool` /
  `pipeline` / `pseudo_metric` (V3 + V4 dev children, k >= 1; PB 2,111 pairs, PRMB 6,907); its arrays are asserted equal
  to agentS2's stored `pseudo_*` arrays, and Rule C's flags are re-derived and asserted equal to `flagsC`.
- Threshold procedure (Rule C's): reference = sg over the candidate-flagged pseudo-clean steps (or the aggregate over
  pseudo-clean answers for V3); threshold = (1 - beta) quantile; beta = argmax of the rule's own pseudo-metric on the
  .01 grid, ties -> largest beta. Same procedure on both benchmarks, chosen per benchmark.

## The three variants (exact)
Per answer; keepC = f0 & (sg > tauC) is Rule C (tauC 1.4024 PB / 2.0353 PRMB); first(f) = earliest flag; any(f) =
at least one flag.

- **V1 INTER (direction (a): fusion of the two heads at the GAP level).** I = f0 & GAP(sg) (a step is a candidate only
  if BOTH heads' within-answer largest-gap cuts select it); keepI = I & (sg > tauI); flags = keepI.
  tauI by the procedure on I: PB beta .51, tauI 1.5045; PRMB beta .50, tauI 1.9791.
- **V2 IB (direction (b), max aggregation).** open/close = Rule C's decision (max of head 2 over head-1 candidates >
  tauC); location = head 1's earliest GAP flag; flags = keepI | (first(f0) & any(keepC)). No new parameter.
  PB prediction = first(f0) in every Rule-C-open answer (identical open set); PRMB flags = V1's plus that earliest flag.
- **V3 IB-MEAN (direction (b), aggregator chosen label-free).** m = mean of sg over the answer's f0 flags;
  open = m > tmean; flags = (keepI | first(f0)) & open. tmean = (1 - b) quantile of m over pseudo-clean answers, b by
  the procedure with tauI fixed: PB b .54, tmean 1.3647; PRMB b .53, tmean 1.8697. The aggregator (mean) was chosen
  among {max, mean, top-2 mean} by the pseudo-metric of this structure; mean won on both benchmarks.

Real-dev footprint vs Rule C (label-free): PB V1 102 answers report a later step, 41 closed; V2 108 report an earlier
step; V3 53 earlier, 88 closed, 4 opened (0-flag share .350 / .326 / .375 vs .326). PRMB flags 5,146 / 5,429 / 5,154 vs
5,444 (0-flag share .168 / .168 / .204 vs .176).

## Label-free evidence and pre-stated expectations (not a selection on labels)
- Prefix pseudo-metric (PB / PRMB): Rule C 29.61 / 58.53; V1 31.10 / 58.83 (parent-cluster bootstrap of the
  difference at fixed taus: PB +1.46 [0.74, 2.26], PRMB +0.30 [0.18, 0.44]); V2 27.14 / 58.02; V3 27.86 / 58.41.
- The prefix pseudo-benchmark has its corrupted step always at the END of the prefix, so it rewards later locations.
  Two label-free checks point the other way for location: (i) full synthetic children (steps after k present, parent
  without a GAP flag before k): exact-k hit PB V3/V4 Rule C .389/.585, V1 .350/.551, V2 (= earliest GAP flag)
  .404/.585; (ii) channel profiles at the moved steps (SSL summary: first error = jump, later error = raised level):
  V1 moves from jump-like steps (realized_z +.69) to level-like steps (entropy +1.18, realized_z -.05); V2 moves to
  earlier jump-like steps.
- Expectation written before labels: V1 PB lower, PRMB higher; V2 PB higher (location), PRMB uncertain; V3 PB
  uncertain, PRMB lower. V1 is kept because it is the pseudo-benchmark's best fusion design (the brief's calibration
  tool); its result tests that tool's location bias.
- Rejected label-free (reported, not evaluated): score-level L-SML / Parisi fusion of s0, sg, sC (s0 is answer-relative
  and weakens the no-error decision; pseudo 27.1 PB); any sC answer gate AND / OR the step filter (the matched pairs
  are blind to answer-level difficulty: joint calibration collapses to Rule C, <= 3 answers changed); linear sg + sC
  (pseudo prefers a negative sC weight, an artifact of matched pairs, also on the less contaminated pairs).

## Evaluation (after this file; `eval.py`)
Per benchmark, each variant: PB F1, per-subset F1, err-acc, clean-acc, SLA, 0-flag share; PRMBench PRMScore and 0-flag
share. Paired differences (load_dev group bootstrap, 2,000 draws, seed 20261118) vs Rule C (95% CI and Bonferroni
98.33% CI over the 3 variants) and vs no gate (f0). Pre-declared success = the brief's "promising" criterion.
Post-evaluation, label-using diagnostics (rules unchanged): (1) decomposition of each PB change vs Rule C over the
changed answers (closed: clean / wrong with Rule C hit / wrong with Rule C miss; relocated: Rule C hit -> miss,
miss -> hit, both miss; opened likewise); (2) real dev curve of each variant's threshold parameter (synthetic vs real
optimum); (3) PRMBench: error share among the flags that differ from Rule C's.

# agentP2 frozen rules: threshold structure in head 2 (sg unchanged)

Written 2026-11-22 11:39 IST, BEFORE any code of agentP2 read a gold label for these rules.

Labels read so far by agentP2: only the brief's parity gate (`parity.py`: Rule C flags and f0, reference arms only;
PASS: PB F1 43.6362, PRMBench 68.9099, f0 68.3277). Every other script (`p2lib.py`, `fam.py`, `explore1-6.py`,
`rules.py`) runs on a dev pool whose label attributes (lab, err, y_ans, wrong_step, clean_step, keep, cls) are deleted
right after `load_dev`, so any access would raise. The only "error" array in that code is the synthetic pseudo error at
step k of the V3/V4 pairs. Metadata used: PB subset name (V1, PB only), #steps n, #GAP candidates m. No label-based
number for any rule below has been computed.

## Self-supervision signal (unchanged from Rule C)
The agentS2 matched-prefix pseudo-benchmark, rebuilt with `agentS2/pseudo.py` functions (`prefix_pool`, `pipeline`,
`pseudo_metric`, `subset_of`) and checked bit-identical to `agentS2/out/RULES_<bench>.npz` (flags, sg, k, lengths,
families, parents). Pseudo-clean = parent steps 0..k, pseudo-wrong = V3/V4 child steps 0..k (error = k).
Selection criterion = the agentS2 pseudo-metric (PB: mean over the 4 subsets of HM(exact hit of k on pseudo-wrong,
0 flags on pseudo-clean); PRMBench: PRMScore with error step k). Rule C is reproduced exactly (PB beta .51 tau 1.4024;
PRMB beta .46 tau 2.0353; real flags equal to agentS2 flagsC, asserted in `rules.py`).

## The three variants (same procedure on both benchmarks; code `rules.py`, output `out/RULES_P2_<bench>.npz`)

**V1_SEL - selective stratified tau.**
- Strata: PB = subset (metadata); PRMBench = #steps quintile with real-dev edges np.quantile(n, [.2,.4,.6,.8]) =
  [7, 9, 13, 18] (searchsorted 'left'). A pseudo pair is placed by its PARENT's #steps; a real answer by its own.
- tau_g = Rule C tau. For each stratum s: tau_s* = argmax over TAUS = -0.50, -0.45, ..., 4.50 of the pooled
  pseudo-metric with every other stratum at tau_g (ties -> smaller tau).
- Adopt tau_s* only if the 90% interval (q05, q95) of tau_s* - tau_g over 200 parent-question-group bootstrap draws
  (seed 20261122; tau_g and tau_s* refitted in each draw) excludes 0; otherwise tau_g.
- Rule: keep GAP flag iff sg > tau of its answer's stratum. 0 surviving flags -> "no error"; else earliest flag.
- Chosen: PB olympiadbench tau 2.00 (q05..q95 of the shift [.12, 1.02]); gsm8k, math, omnimath stay 1.4024.
  PRMBench: stratum 0 (n <= 7) tau 0.35, stratum 1 (n 8-9) 1.05, stratum 4 (n > 18) 4.40; strata 2, 3 stay 2.0353.
- Real dev (label-free counts vs Rule C): PB 0-flag share .368 (Rule C .326), 89 first flags changed, 72 answers newly
  closed. PRMB 0-flag .220 (.176), keep .599 of GAP flags (.668), 383 newly closed, 229 newly opened.

**V2_SDK - Sidak extreme-value step filter.**
- An answer with m GAP candidates keeps flag t iff sg_t > tau(m), tau(m) = (1 - p_m) quantile of the Rule C reference
  (sg at GAP-flagged pseudo-clean steps), p_m = 1 - (1 - A)^(1/m): the per-answer chance that a null flag survives is
  A for every m (independence). m = 1 gives Rule C's form with beta = A.
- A = argmax of the pseudo-metric on the agentS2 grid 0, .01, ..., 1 (ties -> largest A).
- Chosen: PB A = .51 (tau(1..4) = 1.40, 2.51, 3.08, 3.45); PRMB A = .68 (tau(1..4) = 1.03, 2.16, 2.79, 3.17).
- Real dev: PB 0-flag .488, 275 newly closed (all m >= 2), 372 first flags changed. PRMB 0-flag .219, keep .502,
  303 newly closed, 153 newly opened.

**V3_SDG - Sidak answer gate + Rule C location (hysteresis with tau_hi(m) from V2's formula, tau_lo = Rule C tau).**
- Open iff some GAP flag has sg > tau(m) (formula of V2, its own A); in open answers keep GAP flags with sg > tau_C.
- A = argmax of the pseudo-metric on the grid (ties -> largest A).
- Chosen: PB A = .51 (open/close decisions identical to V2; only the location in open answers differs: Rule C's);
  PRMB A = .48 (tau_hi(1..4) = 1.94, 3.01, 3.44, 3.74).
- Real dev: PB 0-flag .488, 275 newly closed, 0 opened. PRMB 0-flag .348, keep .476, 602 newly closed.

## Label-free evidence behind the choice (pseudo-benchmark; cross-fit = fit on one parent-group half, score the other)
| | PB pseudo | PB cross-fit | PRMB pseudo | PRMB cross-fit |
|---|---|---|---|---|
| Rule C | 29.61 | 28.91 | 58.53 | 58.52 |
| V1_SEL | 30.28 | (bootstrap-gated) | 60.00 | (bootstrap-gated) |
| V2_SDK | 31.91 | 31.11 | 60.39 | 59.90 |
| V3_SDG | 29.92 | 29.18 | 59.33 | 59.40 |

Explored and NOT frozen (all label-free; `explore2-6.py`, `out/EXPLORE*.json`):
- hysteresis on prefixes: degenerate by construction (tau_lo = tau_hi chosen; in a prefix every other flag precedes the
  corrupted last step, so a lower tau_lo can only add misses). On full V3/V4 children (exact hit of k) the hit rate is
  also maximal at tau_lo = tau_hi (PB 21.7 vs 20.2 at -inf); only the parent-quiet subset prefers a lower tau_lo (biased);
- relative-position and first-step thresholds: large pseudo gains (PB cross-fit up to 35.7) that come from the
  construction (error = last prefix step; k >= 1 so step 0 is never a pseudo error); per-position null normalisation and
  real-pool position detrending lose or are not chosen (lambda = 0);
- free per-stratum taus (subset, parent length, own length): in-sample gains, cross-fit losses on PB; own-length strata
  exploit the prefix-length artifact (real 0-flag .48 PB / .70 PRMB); Sidak by n: real 0-flag .556 PB;
- Sidak with gamma chosen by the pseudo-metric picks the grid edge gamma = 2: gamma fixed at 1 instead (the correction itself).

Expectation stated before evaluation: the pseudo-clean per-answer open rate is flat in m (PB .56/.58/.54/.63 for m =
1..4), so V2's pseudo gain comes mostly from location in multi-flag prefixes (all extra flags precede the corrupted
step), which real answers do not share; V3 isolates the answer-gate part (small pseudo gain on PB). V1's PRMBench
strata follow mean k (3.0 -> 14.4 by stratum), so its PRMB taus may also be prefix-length driven. A negative result is
expected to be likely.

## Evaluation (pre-declared, `eval.py`, written after this file; no rule change afterwards)
Per benchmark, 2,000-draw question-group bootstrap of `load_dev` (seed 20261118):
- PB: F1, per-subset F1, err-acc, clean-acc, SLA, 0-flag share; PRMBench: PRMScore, 0-flag share, flag keep share.
- Paired differences vs Rule C (agentS2 flagsC) with 95% CI and Bonferroni 98.33% CI over the 3 variants; vs no gate
  (f0) with 95% CI; per-subset PB F1 differences vs Rule C (95%).
- Promising iff PB F1 - Rule C has 95% lower bound > 0 AND PRMB - Rule C >= -0.20 with 95% upper bound > 0.
- Post-evaluation label-using diagnostics, marked as such: real per-stratum optimum tau (V1) and real curve over A
  (V2, V3) vs the synthetic choice; PB decomposition V3 - Rule C (answer gate) and V2 - V3 (location); composition of
  the answers each variant newly closes.

## Hashes (sha256)
p2lib.py 0fa2414c...81be; fam.py d2c97739...b2; rules.py 8c04288e...48b65; explore2.py (imported by nothing frozen)
9b1e12bf...afac; out/RULES_P2_processbench.npz 59fff099...bf8e; out/RULES_P2_prmbench.npz 30161513...c6df;
out/RULES_P2.json 13eca826...4578. Flag packbits sha16: PB V1 9f3145fb7591fa64, V2 ab75949b00f61175,
V3 1fa341601580cb7b; PRMB V1 0edc4aa19bd4fca7, V2 cc500d257796fcfe, V3 2f987c02063dbea1.

# agentP4 plan and label-free selection criteria (written 2026-11-22 11:11:17 IST, before any alternative design's tau was computed)

Labels read so far: only the brief's parity gate on the reference flags (Rule C flagsC, f0): PASS (out/PARITY.json).
Harness check (label-free): design.py reproduces Rule C exactly (beta .51 / tau 1.40236 PB, .46 / 2.03531 PRMBench, identical flags).

Known from the brief (label-derived, cannot be un-known): the single-tau real optimum sits at beta .46 (PB) / .51 (PRMBench)
of Rule C's reference distribution; V3-only works on PB, V4-only on PRMBench. I will NOT convert these into tau targets,
will not compare candidate taus with them before freezing, and will not use the V3/V4 finding to pick a family mixture.

Structure kept: one tau per benchmark; flags = f0 & (sgC > tau); tau = (1 - beta) quantile of sg over the GAP-flagged
pseudo-clean steps of the included pairs; beta grid .00-1.00; argmax of the pseudo-metric, ties -> largest beta.

A priori principles (decided now):
1. Metric structure: the pseudo-metric is the benchmark's official metric under its official inclusion rules. PB: average
   over subsets of HM(exact first-error hit, clean acc) (Rule C already). PRMBench: PRMScore pools only erroneous
   answers ('correct' rows are out of the official pool, ssl_data.py), so the pseudo-clean prefixes leave the metric.
2. Length realism: the real gate acts on full answers; pseudo prefixes are much shorter (PB 4.9 vs 7.5 steps,
   PRMBench 7.8 vs 13.6). The real #steps distribution is label-free metadata, so it can be matched.
3. Contamination: pseudo-clean prefixes should be clean; the only label-free proxy is the pipeline's own suspicion
   (the parent's first GAP flag on the full answer is after the prefix end).
4. Stability: PB needs about 400 pairs (brief); effective sample size (ESS) of a weighted design must stay >= 400.

Label-free criteria to decide which corrections enter the frozen variants:
- L: tau* of long vs short prefixes (pseudo-benchmark strata) differ by more than ~2 bootstrap SDs -> length matters.
- C: tau* of filtered vs unfiltered pairs differ by more than ~2 bootstrap SDs -> contamination matters.
- among several implementations of one principle, prefer the one with ESS >= 400 and the lowest group-bootstrap SD of tau*.
- variants are ordered as nested corrections, so that each added correction is attributable.

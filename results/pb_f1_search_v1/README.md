# Five-agent search to raise ProcessBench F1 of Rule C (2026-11-22, Step 530)

Omri asked (2026-11-22) for five agents to look for ways to raise ProcessBench (PB) F1 with the current method without
hurting PRMBench. The current method is two heads, L-SML, GAP and the synthetic pseudo-benchmark: "Rule C", frozen
2026-11-19 in `results/ssl_step_threshold_v1/`.

**Outcome:** none of the 15 frozen variants met the pre-declared criterion. Omri asked to keep two leads for further
development (section 3). The negative result itself is in `NEGATIVE_RESULT.md`.

## 1. Setup
- **Population:** dev side only. ProcessBench: 1,695 answers / 1,423 question groups. PRMBench: 3,499 answers / 354
  groups.
- **Telemetry:** standalone Qwen2.5-Math-7B-Instruct, no PRM.
- **Agents' workspace:** a copy of the 2026-11-19 harness, with every test-side label removed (1,705 PB and 3,470
  PRMBench answers masked). `verify/verify_ws.py` checks that the copy reproduces Rule C exactly (PB 43.6362,
  PRMBench 68.9099) and that no test label is left.
- **Protocol** (`BRIEF.md`):
  - one direction per agent;
  - unlimited label-free exploration;
  - at most 3 variants per agent, written to `FROZEN.md` before any of the agent's code read a label;
  - the same label-free procedure on both benchmarks.
  - The file times confirm this order for every agent: `FROZEN.md` before `EVAL.json`.
- **Pre-declared "promising" criterion:**
  - PB F1 minus Rule C has a 95% CI lower bound above 0; and
  - PRMBench minus Rule C is at least -0.20, with a 95% CI upper bound above 0.
- **Verification:** `verify/verify_agents.py` re-scored all 15 frozen flag sets through the harness metric directly
  (2,000 group-bootstrap draws). It reproduced every number in the agents' reports (`verify/VERIFY_AGENTS.json`).

## 2. Results (dev; source `verify/VERIFY_AGENTS.json`)

| agent / direction | variant | PB F1 | Δ vs Rule C [95% CI] | PRMBench | Δ vs Rule C [95% CI] |
|---|---|---|---|---|---|
| reference | Rule C | 43.64 | — | 68.91 | — |
| P1 location | V1 head-2 change-point back-off | 44.40 | +0.76 [-0.30, +1.92] | 69.17 | +0.26 [+0.09, +0.42] |
| P1 location | V2 head-1 change point | 43.66 | +0.03 [-1.23, +1.36] | 69.24 | +0.33 [+0.07, +0.59] |
| P1 location | V3 earlier of V1 and V2 | 43.84 | +0.20 [-1.28, +1.70] | 69.14 | +0.23 [-0.05, +0.50] |
| P2 threshold | V1 selective per-stratum tau | 43.53 | -0.11 [-0.81, +0.57] | 69.40 | +0.49 [+0.06, +0.91] |
| P2 threshold | V2 Sidak step filter | 41.56 | -2.08 [-4.25, +0.19] | 67.59 | -1.32 [-1.77, -0.88] |
| P2 threshold | V3 Sidak answer gate | 41.32 | -2.32 [-4.08, -0.57] | 66.53 | -2.38 [-2.91, -1.89] |
| P3 two heads | V1 both heads' GAP cuts | 42.46 | -1.18 [-2.59, +0.09] | 69.06 | +0.15 [-0.04, +0.35] |
| P3 two heads | V2 head-1 location | 42.82 | -0.81 [-1.83, +0.17] | 68.90 | -0.01 [-0.24, +0.20] |
| P3 two heads | V3 mean-sg answer gate | 43.16 | -0.47 [-1.85, +0.84] | 68.65 | -0.27 [-0.52, -0.01] |
| P4 pseudo-benchmark | V1 bootstrap-median tau | 43.74 | +0.11 [-0.89, +1.04] | 68.98 | +0.07 [-0.00, +0.16] |
| P4 pseudo-benchmark | V2 + length reweighting | 44.09 | +0.46 [-1.02, +1.84] | 67.68 | -1.23 [-1.56, -0.90] |
| P4 pseudo-benchmark | V3 + metric matching | 42.60 | -1.03 [-2.85, +0.66] | 68.86 | -0.05 [-0.37, +0.25] |
| P5 head-2 score | V1 regroup + Parisi + SML | 43.08 | -0.55 [-2.49, +1.38] | 68.89 | -0.02 [-0.25, +0.22] |
| P5 head-2 score | V2 Parisi + SML, Rule C groups | 42.44 | -1.19 [-2.64, +0.28] | 68.66 | -0.25 [-0.54, +0.05] |
| P5 head-2 score | V3 C4.U-style levels + jumps | 41.44 | -2.19 [-4.86, +0.48] | 68.92 | +0.01 [-0.31, +0.33] |

Exact definitions of every variant are in `agents/agentP<k>/FROZEN.md`. The flags are in
`agents/agentP<k>/out/*.npz`.

## 3. Two leads kept for development (Omri, 2026-11-22)

### Lead 1: location back-off to the head-2 change point (agentP1, V1 "CPG")
- **Rule.** Keep Rule C's kept flags K = f0 & (sg > tau), so every answer's open/closed decision is exactly Rule C's.
  C0 is Rule C's report (the earliest kept flag). Then:
  - compute the change point of sg over the whole answer:
    t* = argmax over t = 1..m-1 of sqrt(t(m - t)/m) * (mean sg[t:] - mean sg[:t]) (a single mean-shift / CUSUM
    onset; first maximum on ties);
  - report t* if t* < C0 and sg[t*] > tau, otherwise C0.

  There is no new parameter (`agents/agentP1/FROZEN.md`, `agents/agentP1/p2_rules.py`).
- **Numbers** (dev):
  - PB 44.40, +0.76 [-0.30, +1.92]: accuracy on erroneous answers 34.38 -> 35.45; clean-answer accuracy unchanged.
  - PRMBench 69.17, +0.26 [+0.09, +0.42].
- **Why it is promising** (`agents/agentP1/out/RESULT.json`):
  - In 33.2% of the 901 opened wrong PB answers, Rule C reports a step after the gold first error.
  - V1 changes the report in 140 of them: 44 become correct, 31 become wrong.
  - It is the only direction with a positive PB sign that does not cost PRMBench.
- **Known limit:** the synthetic exact-hit signal got the sign right but over-stated the size and mis-ranked the
  three P1 variants. The prefix pseudo-benchmark cannot calibrate a location rule: its error is always the last step
  and never step 0.
- **Next:** calibrate and test it on full-answer synthetic children with errors anywhere, including step 0
  (`results/synthetic_benchmark_v2/PLAN.md`).

### Lead 2: selective per-stratum tau (agentP2, V1 "SEL")
- **Rule.**
  - Strata: PB uses the subset; PRMBench uses #steps quintiles with dev edges [7, 9, 13, 18].
  - For each stratum, tau_s* = argmax of the pooled pseudo-metric over a 0.05 grid, with every other stratum at
    Rule C's tau.
  - tau_s* is adopted only if the 90% bootstrap interval (200 parent-group draws) of tau_s* - tau_g excludes 0.
  - Chosen: PB OlympiadBench tau 2.00, the other subsets 1.402; PRMBench n <= 7: 0.35, n 8-9: 1.05, n > 18: 4.40,
    the rest 2.035 (`agents/agentP2/FROZEN.md`).
- **Numbers** (dev):
  - PB 43.53, -0.11 [-0.81, +0.57];
  - PRMBench 69.40, +0.49 [+0.06, +0.91]. The Bonferroni 98.33% interval [-0.04, +1.00] includes 0.
- **Why it is promising** (`agents/agentP2/out/RESULT.json`, `report_notes`): the synthetic per-length shifts point
  the same way as the real per-stratum optima on all 3 adopted PRMBench strata.
- **Caveat** (`agents/agentP2/FROZEN.md`): PRMBench strata follow the mean synthetic k (3.0 -> 14.4), so the
  PRMBench taus may partly be a prefix-length effect of the pseudo-benchmark. It is a PRMBench-only lead on
  already-inspected dev data.
- **Next:** re-derive the strata taus on the full-answer synthetic benchmark v2, where the prefix length no longer
  tracks k.

## 4. What the search taught (sources in `agents/`)
- **A single global threshold is near its real optimum.**
  - The best single tau chosen with dev labels gives PB 44.28 (`agents/agentP4/out/RESULT.json`), against Rule C's
    43.64.
  - Per-subset label-tuned taus reach about 44.7 (`agents/agentP2/out/RESULT.json`).
- **Rule C's head-2 score separates best among the tried constructions.** Even at their best label-chosen
  thresholds, the new heads reach 43.27 / 43.31 / 41.57 against 44.09 (`agents/agentP5/out/RESULT.json`).
- **The prefix pseudo-benchmark has structural blind spots:**
  - its error is always the last prefix step;
  - it has no error at step 0, while 11.8% of erroneous PB dev answers fail there (GSM8K 16.3%, MATH 20.1%;
    `agents/agentP5/out/RESULT.json`);
  - matched prefixes cannot see the answer-level score (`agents/agentP3/FROZEN.md`);
  - its bias points opposite ways on PB and PRMBench (`agents/agentP4/out/RESULT.json`).
- **The answer-level "no error" decision still dominates the gap.**
  - A correctness oracle with GAP's location gives 54.8.
  - A Sidak gate closed 275 PB answers holding 57 exact Rule C hits (`agents/agentP2/out/RESULT.json`).

## 5. Caveats
- **Dev evidence, after selection.** Every number is on dev data already inspected in earlier work, after selection
  among 15 variants.
- **The PB test side is no longer untouched.** It was used once on 2026-11-19, so any adopted variant needs a
  declared confirmation route.
- **The brief leaked the optimum.** `BRIEF.md` printed the label-optimal beta of Rule C's single tau. Threshold-type
  designs (P2, P4) could infer the target tau from it. P4 disclosed this; it noticed only after its design was fixed
  (`agents/agentP4/out/RESULT.json`, `disclosures`). Nothing passed, so the conclusion does not depend on it. Do not
  put label-derived optima in future briefs.
- **Missing reports.** The harness blocked `REPORT.md` files from subagents, so the reports live inside each
  `RESULT.json`.

## 6. Reproduction
- **Rebuild the workspace:** copy the 2026-11-19 harness (`code/` = `results/ssl_one_experiment_v1/*.py` on
  `claude/ssl-one-experiment-2026-11-18`; `harness/common.py` and `helpers.py`; `agentS2` =
  `results/ssl_step_threshold_v1/dev_rule_agentS2/`).
- **Data:** the W data come from `gdrive:hallucination_detection/cluster_results/ssl_one_experiment_v1/aircc/`
  (steps STEPS_*_{C,V3,V4}.npz; inputs SIDECAR_*, SPLIT.json, prmbench_C_labels.json) plus
  `results/prm_boost_processbench_v1/local/processbench_gold.json`.
- **Mask the test labels** as in `verify/verify_ws.py`, then run it: it must print PARITY PASS.
- **Re-score the agents:** `python verify/verify_agents.py <WS> <OUT.json>`.
- The agents' scripts keep their original absolute workspace path.
- The `.npz` flag files sit under the repo's `results/**/*.npz` ignore rule and need `git add -f`.

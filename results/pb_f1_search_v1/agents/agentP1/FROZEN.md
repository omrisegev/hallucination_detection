# agentP1 FROZEN rules - P1 "Location: which step to report"

Frozen: 2026-11-22 11:19 IST (`date` printed 11:18:34 IST right before this file was written), BEFORE any gold label of
these rules was read.

Labels read so far by agentP1: only the brief's parity gate (`p0_parity.py`: score_flags of Rule C's `flagsC` on both
benchmarks and of `f0` on PRMBench; PASS, `out/PARITY.json`). No other agentP1 code touches Cd.lab, Cd.err, Cd.y_ans,
wrong_step, clean_step, keep, cls, or the label-based entries of load_dev's `ev0` (only `ev0['W']` is used). All
exploration (`e1_explore.py` ... `e5_explore.py`) and the rule file (`p2_rules.py`) are label-free.

## What is kept from Rule C (unchanged)
- Head 1 s0, GAP flags f0, head 2 sg (oriented +1 on both benchmarks), tau of Rule C recomputed exactly from agentS2's
  stored pseudo-benchmark arrays (`(1 - beta)` quantile of pseudo-clean GAP-flagged sg): PB tau = 1.4023637527655426
  (beta .51), PRMBench tau = 2.035306788637433 (beta .46). `f0 & (sg > tau)` reproduces `flagsC` exactly (asserted).
- Kept flags K = f0 & (sg > tau). **Open / closed decision of every answer = Rule C exactly** (open iff K non-empty).
  Hence PB clean-acc and the 0-flag share are identical to Rule C by construction; only the reported step of opened
  answers changes.
- C0 = Rule C's report = earliest kept flag.

## The three variants (no new parameter; identical procedure on both benchmarks)
Change point of a sequence x_0..x_{m-1} (m >= 2): t*(x) = argmax over t = 1..m-1 of sqrt(t (m - t) / m) * (mean x[t:] -
mean x[:t]) (first maximum on ties); m = 1 -> 0. This is the standard single mean-shift (CUSUM) onset estimate.

- **V1 CPG (head-2 change-point back-off, guarded).** t* = t*(sg over the whole answer). Report t* if t* < C0 and
  sg[t*] > tau (the onset step passes Rule C's own head-2 threshold); otherwise report C0.
- **V2 CPP (onset of the head-1 rise that reaches C0).** If C0 = 0 report 0; otherwise report t*(s0[0..C0]) (the change
  point of head 1 inside steps 0..C0, a value in 1..C0).
- **V3 MIN.** Report min(V1, V2).

All three report a step <= C0 (never later). Flag set of a variant (used for the PB prediction = earliest flag, and for
PRMBench PRMScore): Rule C's kept flags K plus the reported step r (nothing removed, since r <= C0). Closed answers:
no flags. Rule file: `out/RULES_P1_<bench>.npz` (keys `flags_V1_CPG`, `flags_V2_CPP`, `flags_V3_MIN`, `rep_*`, `C0`).

Metadata: only the step order inside each answer (the change point is defined on the step sequence; answer length enters
only through the statistic's sqrt(t (m - t) / m) weight). No PB subset name, no length strata, no position prior.

## How the readouts were chosen without labels (self-supervision)
- Signal: dev V3 / V4 children (full answers, step k corrupted, k >= 1), scored by the real-answer pipeline of load_dev
  (R0 -> s = X @ W -> GAP; sg = RankGauss(dev pool) @ Wg), Rule C's gate with the frozen tau. The corruption has a known
  location k; the child's level shift starts at k. Target = exact hit of k among opened children.
- Contamination guard (the parent's own earlier real errors): every readout was scored in four parent filters - none;
  parent has no GAP flag before k (brief's suggestion); parent has no kept (Rule C) flag before k; parent closed by Rule C
  - and also by the child-minus-parent difference P(r_child = k) - P(r_parent = k), which cancels shared contamination.
  Filters bias against (none) or for (filtered) earlier reports, so a readout had to gain in the filtered cells of BOTH
  families on BOTH benchmarks without losing in the unfiltered ones.
- Why it should transfer: the SSL line found that a real first error is a jump on all channels that starts a raised level
  (later errors keep the level). When the first error itself is not a kept flag, Rule C reports a later kept flag; the
  onset (change point) of the rise points back to the first error. The guard in V1 asks the onset step to pass the same
  head-2 threshold as Rule C. Synthetic change rates match the real dev change rates (PB V1 13.6% real vs 13.8% / 11.5%
  V3 / V4 children; PRMB 9.9% vs 10.6% / 12.5%), so the children are a fair stand-in for this readout.
- Label-free evidence (`out/RULES_P1_LABELFREE.json`; d_hit = synthetic exact-hit change vs C0 among opened children,
  points, 95% group-bootstrap CI over parent question groups, 1,000 draws):

  | bench | family | variant | none | no GAP flag before k | no kept flag before k | parent closed |
  |---|---|---|---|---|---|---|
  | PB | V3 | V1 CPG | -0.2 [-1.4, 1.0] | +0.9 [-2.0, 3.7] | +0.9 [-1.6, 3.3] | +1.6 [0.0, 5.4] |
  | PB | V3 | V2 CPP | -0.2 [-1.5, 1.2] | +2.0 [-1.1, 5.1] | +0.4 [-2.6, 3.4] | +7.8 [-1.8, 18.3] |
  | PB | V3 | V3 MIN | +0.1 [-1.4, 1.7] | +3.3 [-0.4, 7.0] | +1.7 [-1.7, 5.3] | +9.4 [0.0, 20.3] |
  | PB | V4 | V1 CPG | +0.5 [-1.5, 2.6] | +6.9 [1.7, 12.7] | +5.5 [2.3, 8.9] | +2.6 [0.0, 5.8] |
  | PB | V4 | V2 CPP | +1.8 [-0.8, 4.4] | +9.5 [3.2, 15.9] | +6.0 [2.3, 10.1] | +3.5 [-0.9, 8.3] |
  | PB | V4 | V3 MIN | +1.8 [-1.0, 4.6] | +12.1 [4.7, 19.4] | +7.8 [3.7, 12.4] | +3.5 [-0.9, 8.3] |
  | PRMB | V3 | V1 CPG | +0.6 [0.1, 1.2] | +1.5 [0.5, 2.7] | +1.4 [0.4, 2.5] | +0.0 [0.0, 0.0] |
  | PRMB | V3 | V2 CPP | +0.1 [-0.8, 1.1] | +1.5 [-0.1, 3.2] | +0.7 [-0.8, 2.4] | +4.3 [-3.3, 12.9] |
  | PRMB | V3 | V3 MIN | +0.5 [-0.5, 1.5] | +2.3 [0.6, 4.2] | +1.5 [-0.3, 3.3] | +4.3 [-3.3, 12.9] |
  | PRMB | V4 | V1 CPG | +1.6 [0.8, 2.5] | +5.7 [4.3, 7.3] | +4.9 [3.6, 6.2] | +0.6 [0.0, 1.6] |
  | PRMB | V4 | V2 CPP | +2.4 [1.3, 3.4] | +8.1 [6.2, 9.9] | +5.6 [3.8, 7.3] | -2.2 [-6.2, 1.9] |
  | PRMB | V4 | V3 MIN | +3.0 [1.7, 4.1] | +10.3 [8.3, 12.2] | +7.5 [5.7, 9.4] | -2.2 [-6.2, 1.9] |

  V1 is the most robust (no negative filtered cell); V2 and V3 have larger mean gains and one negative cell (PRMBench V4,
  clean parents). Real dev exposure (share of opened answers whose report changes): PB 13.6 / 17.5 / 23.8%, PRMBench
  9.9 / 24.9 / 27.6%; added flags vs Rule C's kept flags: PB +156 / +200 / +272 (of 2,044), PRMBench +285 / +719 / +797
  (of 5,444).
- Rejected on the same synthetic evidence (not evaluated with labels): later-moving readouts (max-sg / max-s0 / largest
  jump / first kept flag after the change point), earliest GAP flag, first crossing of head 2 at or below tau,
  unguarded back-off on sg, epidemic-segment onsets, z / statistic guards, and their parameter values.
- Label-free designs explored: 92 readout designs (each parameter value counted), in e1 (42), e2 (35), e3 (11), e4 (4).

## Pre-declared evaluation (after this file; `p3_eval.py`)
Dev only, load_dev(bench, draws = 2000), group bootstrap S.Boot (seed 20261118). For each variant and for the references
Rule C (`flagsC`) and no gate (`f0`):
- PB: official average F1, per-subset F1 (gsm8k, math, olympiadbench, omnimath), err-acc (= macro SLA), clean-acc,
  0-flag share; PRMBench: PRMScore, flag rate, 0-flag share.
- Paired differences vs Rule C and vs no gate: 95% group-bootstrap CI and Bonferroni 98.33% CI (3 variants);
  PB F1 and err-acc (clean-acc is unchanged by construction; reported to confirm).
- "Promising" (brief): PB F1 - Rule C 95% CI lower bound > 0 AND PRMBench PRMScore - Rule C >= -0.20 with 95% CI upper
  bound > 0. Every variant is reported; no primary variant is declared (V1 is the most robust synthetically).
- Post-evaluation diagnostics (label-using, rules unchanged, clearly marked): (D1) among opened wrong PB answers, share
  with C0 < / = / > the gold first error; (D2) per variant, changed opened wrong PB answers, gains (new = gold, old not)
  and losses (old = gold, new not), by back-off distance 1 / 2 / 3+; (D3) PRMBench: share of the added flags on gold
  error steps vs the share of Rule C's kept flags on gold error steps, and first-flag-is-first-error among wrong answers;
  (D4) synthetic vs real agreement of the three variants (synthetic d_hit vs real change in hit rate among opened wrong
  answers). No other readout is evaluated with labels.

## Hashes (sha256)
- p1_lib.py bf757d8a149163056cc373594503d5af4f87f0243703bdde9daa51bc8cdbf4c3
- p2_rules.py 26935a2620181ba187aa5a173689644c8ecbd72db5112fa940078ef6e0d3c1b6
- out/RULES_P1_processbench.npz a853e7b8af970db409ab28f978d48ee04fe9e020ba11b98770e7f8788d7a0a09
- out/RULES_P1_prmbench.npz 06f596bb6c6dffe9fa800b7a611a6838ee4c28f5603355603080cd3903180b3e
- out/RULES_P1_LABELFREE.json 933cc99485975c4e1c3849140a329b11d1f8505b02577786dd6f99ae2a5ec421
- packbits sha256[:16] of the flags: PB V1 3c330ba2fca59fd9, V2 10e11ba611b62a76, V3 0321ff811f85371f;
  PRMBench V1 925eb75ccabfa177, V2 68db816d6bf2a1de, V3 09caa125f9d09054.

# Shared brief: self-supervised choice of the "flag / no-flag" threshold (2026-11-19)

## Goal
Find a rule, fitted WITHOUT labels, that decides for each answer how many steps to flag (including ZERO), so that
- ProcessBench (PB) official F1 goes up, and
- PRMBench official PRMScore goes up,
compared with the label-free references below. The rule should exploit the dataset itself in a self-supervised way
(pseudo-tasks, synthetic corruptions, positional structure, cross-view agreement, surrogate nulls, ...).
Estimating the dataset error rate pi is allowed but NOT required; rules that avoid pi are especially welcome.

## Data and harness (dev side only)
Workspace: WS=/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws
Python: /Users/osegev/Desktop/hallucination_detection/.venv/bin/python  (numpy, scipy, sklearn available)
Run from $WS with HD_ROOT=$WS/hd. Import the loader exactly as agentX1 does:
    sys.path.insert(0, f'{WS}/agentX1'); from common import load_dev, RA, L, S, D
    B = load_dev('processbench')   # or 'prmbench'
Returned dict: Cd (dev pool; Cd.off answer offsets into the step arrays, Cd.n answers), rawC (16 raw telemetry
channels per step: 11 token-readout + 5 step channels, from a standalone model, NO PRM), X0 (the 16 columns after the
method-of-record R0 normalisation), s0 (L-SML step score of the method of record, higher = more suspicious),
f0 (GAP flags: per answer, cut at the largest gap of the sorted step scores, cap ceil(n/2); always >= 1 flag),
sC (answer score, higher = riskier), FC (17 answer features), bd (bootstrap: bd.W draws x groups, bd.gi group of
each answer; row 0 = point estimate), n (steps per answer).
Also on disk: W/steps/STEPS_<bench>_{C,V3,V4}.npz and W/inputs/SIDECAR_<bench>_{V3,V4}.jsonl = telemetry of
synthetic corruptions of the same dev answers (V3: last number of step k edited by +-1; V4: step k replaced by a
step from another answer to the same question). Read code/ssl_data.py, code/ssl_stages.py, code/run_analysis.py,
code/mix_v34.py and agentX2/*.py to see how they are loaded. agentX1/*.py and agentX2/*.py are good templates.
Metrics: RA.score_flags(Cd, flags_bool_per_step, bd.W, gidx) gives PB F1/SLA or PRMScore with bootstrap draws in
'_boot'; see agentX1/helpers.py (grid_eval, diff_ci) for paired differences. PB prediction = first flagged step,
or -1 (no error) when an answer has no flag. F1 = harmonic mean of accuracy on erroneous answers (exact first-error
step) and on clean answers (predicted -1), averaged over 4 subsets.

## Parity gate (run first; stop and report if it fails)
- PB, gate = open top round(.646*N) answers by sC, GAP flags only there: F1 41.653, SLA 30.304.
- PRMBench, no gate (f0 as is): PRMScore 68.3277; gate at .8648 by sC: 67.7636.

## References to beat (dev, from agentX1/out/T3_PB_CURVE.json, T4_PRMB.json)
| | PB F1 | PRMBench PRMScore |
|---|---|---|
| no gate (GAP everywhere) | ~0 on the clean side (compute it) | 68.33 |
| LABEL-FREE: spectral third-moment pi-hat (.580 PB / .704 PRMB) + sC gate | 40.98 | 65.73 |
| same pi-hat, length-neutral gate score | 41.23 | 67.45 |
| uses true pi (LABELS): sC gate at pi | 41.65 | 67.76 |
| oracle: correctness gate | 54.82 | 68.93 |
| oracle: close answers whose GAP flags miss every error | - | 72.17 |
A useful label-free rule must beat the label-free rows on BOTH benchmarks (PB > ~41, PRMBench > 68.33), or explain
clearly a trade-off. Length-neutral score = percentile of sC within the quintile of n (agentX1/t2_lengthneutral_labelfree.py).

## What already failed (do not repeat; build on the lessons)
- Answer-level pi estimators are biased toward .5: the answer features share a continuous "difficulty" factor; the
  wrong/clean split is only 13% (PB) / 1% (PRMB) of the off-diagonal covariance (agentX3/out/SCORES.json).
- Injection-based pi estimation (BBE on child-minus-parent reactions) fails even with a perfect anchor (.93/.88 vs .646).
  Synthetic variants fail step-level realism (C2ST AUROC .65-.79). V4 children sometimes REMOVE the parent's error.
- Within-answer largest-gap test vs an i.i.d. Gaussian null (2026-10-21): calibrated but underpowered.
- i.i.d.-step null calibration (pseudo-answers from steps of other answers): reverses the length trend; rejected.
- Pooled nulls (Simes, raw-null), global per-channel thresholds, plug-in posterior thresholds, HMM counts, first-flag
  votes: all lost (HISTORY Steps 503-528, docs/HANDOFF_GSP_AND_COUNT_2026-11-09.md in the repo).
- Error steps form no separate mode in any channel; per-answer z removes answer-level information needed for "0 errors".

## Rules (non-negotiable)
1. DEV ONLY. Never read side=='test' rows. Never touch the PB test halves.
2. Labels (Cd.lab, Cd.err, Cd.y_ans, wrong_step, clean_step, keep) are for the FINAL evaluation only. Before reading
   any label, write <your folder>/FROZEN.md with the exact rule(s), at most 3 pre-declared variants, and the time.
   No tuning on labels after that. If you look at labels for a diagnostic, say so and do not change the rule.
3. Fusion core stays: L-SML step score s0 (or the same 16 channels fused by L-SML) + GAP-style localisation. Your new
   piece is the threshold / count / gate. No replacement detector (no sequence model on raw channels, no supervised
   classifier). No PRM, no new model inference, no GPU, no Best-of-N or cross-answer agreement voting.
4. Report per benchmark: PB F1 and SLA, PRMBench PRMScore, share of answers with 0 flags, paired differences with
   95% group-bootstrap CI vs the label-free reference and vs no gate, and how many variants you tried.
5. Write only inside your own folder $WS/agentS<k>/ (code + out/RESULT.json + out/REPORT.md). Do not modify anything
   else, and do not touch the git repo at /Users/osegev/Desktop/hallucination_detection.
6. Be honest: a negative result is a fine outcome. Say what the self-supervision signal was and why it should
   transfer to real errors. Keep runs under ~40 minutes of compute; run long jobs in the background.

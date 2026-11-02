# AUTO with a PRM that is not z-scored per answer (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `auto_raw.py`, chart `plot.py` -> `01_auto_raw_prm.png`. CPU, 106 s.
PRMBench and Socratic x 4 PRMs. AUTO_RAW = stage-8 AUTO with the PRM risk globally z-scored (answer level kept) instead
of answer-z; the 16 channels as stored (already answer-normalized). Parity: old AUTO reproduces stage 8 in all 8 cells.
The continuous no-binarization ensemble arm is deferred (Omri).

PRMScore minus old AUTO + GAP (95% CI):

| | PRMBench Qwen-7B / Qwen-72B / PURE / RLHFlow | Socratic Qwen-7B / Qwen-72B / PURE / RLHFlow |
|---|---|---|
| AUTO_RAW + GAP | -0.10 / -0.11 / -0.08 / +0.33 | +0.74 / -1.55 / +0.26 / -0.02 |
| old AUTO + global budget | -2.23 / -1.68 / -2.08 / -1.51 | +0.32 / +1.16 / +0.48 / +0.55 |
| AUTO_RAW + global budget (primary) | -2.04 / -1.82 / -1.97 / -1.26 | +1.04 / -0.13 / +0.72 / +0.83 |

Global budget = spectral prevalence x steps (PRMBench .164, Socratic .256), each answer's top step plus the highest fused
scores across the benchmark.

## Readings
- R1: a non-z PRM does not change the old readout consistently (PRMBench about -0.1 except RLHFlow +0.33; Socratic mixed).
- R2 (global selection beats old AUTO + GAP in >= 3/4): PRMBench **0/4**, Socratic **3/4**.
- R3 (beats the raw-PRM-vote count, REPLACE8): **0/4** on both (-1.3 to -10.2; REPLACE8 also uses all 4 PRMs).

## Reading
1. Keeping the PRM's answer level inside AUTO does not make the fused score informative across answers. The
   correlation of the per-answer flag count with the true count stays low (PRMBench .08-.10, Socratic .06-.15; GAP
   .02-.13; REPLACE8 .17/.22). AUTO gives the PRM a small weight among 17 views and the other 16 are answer-normalized,
   so the fused score is still mostly per-answer.
2. On PRMBench, picking the top steps across the benchmark is clearly worse than GAP (-1.3 to -2.2), with or without
   the PRM level.
3. On Socratic the global selection helps, but mostly because GAP flags too few steps there (.70-.79 x errors) and the
   budget raises it to .75: old AUTO, without any answer level, gains about as much (+0.3 to +1.2). The non-z PRM adds
   +0.25 to +0.72 in 3/4 PRMs and -1.29 for Qwen-72B.
4. So the answer-level information has to enter as its own estimate (as in the raw-vote spectral count), not through
   AUTO's step score.

Caveats: development data; pi_hat under-estimates Socratic's prevalence; REPLACE8 is a 4-PRM ensemble, so R3 is context.

Files: `PROTOCOL.json`, `auto_raw.py`, `plot.py`, `RESULTS.json`, `01_auto_raw_prm.png`, `run.log`.

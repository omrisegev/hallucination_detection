# Locked recipe (2026-11-03): AUTO18 + spectral group count

Locked by reading L2 of `PROTOCOL.json` (cat34_spectral_v1), on PRMBench development data. Any change to it gets a new
recipe id.

The recipe works on one PRM × backbone cell, at the same cost as AUTO: one backbone pass plus one PRM.

1. **Inputs, step level.** There are 18 signals:
   - zp = answer-z of the PRM risk arm;
   - the raw PRM error probability p (1 − reward), standardized over the whole benchmark: (p − mean)/sd;
   - the 16 N16 channels as stored (answer-normalized).
2. **Ranking.** L-SML (`lsml_continuous_guarded` defaults, via `stage8_auto_forced_k.fit`) over the 18 signals,
   oriented to correlate positively with zp.
3. **Votes, +1 = error.**
   - zp: the GAP vote.
   - The raw PRM: p > 0.5.
   - Each channel: the GAP vote after orienting the channel by the sign of its correlation with the ranking score.
4. **Groups.** Use the L-SML group assignment of step 2. One vote per group: +1 if the mean of its members' votes is
   above 0. At least 3 groups are needed; otherwise the recipe fails for that cell, with no fallback.
5. **Count.**
   - Fit `spectral_binary` on the group votes, anchored on zp's group.
   - Take the naive-Bayes posterior per step.
   - k = max(1, round(sum of the posterior over the answer's steps)).
6. **Flags.** The top k steps of each answer by the ranking score.

**Not part of the recipe:**
- The neighbor fill. It hurt on PRMBench and helped on Socratic; it stays a separate, open component.
- The 17 raw telemetry channels (CAT34).

**Code:** `results/auto18_spectral_v1/run.py` (arm SPEC18G) and `results/cat34_spectral_v1/run.py` (arm AUTO18+SPEC18G,
which checks parity against it).

**PRMBench (Qwen-7B / 72B / PURE / RLHFlow):** 71.33 / 71.97 / 69.57 / 66.69. Against AUTO+GAP: +1.47 / +1.79 /
+0.51 / +0.76, all with the CI above 0. Socratic, from auto18_spectral_v1 without the fill: 67.99 / 60.15 / 65.56 / 55.39.

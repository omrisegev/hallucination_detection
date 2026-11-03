# The algorithm with nothing answer-z-scored: 16 raw channels + raw PRM (PRMBench, 2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `run.py` (CPU, 16 s). The chart `plot.py` -> `01_all_variants.png` puts
every variant on one chart, together with `cat34_spectral_v1`.
- The raw columns are the CAT34 bundle's columns 17–33: a global rank-normal of each channel, and logit(1−r) for the PRM.
- No vote and no count uses an answer-z. The raw PRM votes with reward < 0.5. Every other channel votes for the global
  top B steps, where B = the number of raw PRM votes.
- Parity passes for AUTO and for the locked recipe in all 4 PRMs.

PRMScore minus AUTO+GAP. Order in each cell: Qwen-7B / Qwen-72B / PURE / RLHFlow.

| arm | − AUTO+GAP | within-AUC | answer AUC |
|---|---|---|---|
| locked recipe (AUTO18 + spectral group count) | +1.47 / +1.79 / +0.51 / +0.76 | .837 / .849 / .813 / .776 | .619 / .634 / .514 / .612 |
| RAW17 + GAP | +0.16 / −0.29 / −0.30 / −0.02 | .830 / .829 / .802 / .773 | .703 / .639 / .499 / .584 |
| RAW17 + spectral count, 17 votes | −0.78 / −0.37 / −0.78 / +0.01 | (same ranking) | |
| RAW17 + spectral group count | −2.45 / −6.75 / −0.95 / −0.62 | (same ranking) | |

The recipe beats every raw-only arm with the CI above 0 in every PRM (−0.75 to −8.54). Readings Z1 and Z2: **0/4**.

**The spectral estimate** (true error rate .158):

| arm | estimated error rate | mean abs. error in voter sensitivity |
|---|---|---|
| recipe | .181 / .192 / .167 / .118 | .09 / .09 / .13 / .15 |
| raw, 17 votes | .116 / .136 / .147 / .138 | .17 / .14 / .18 / .17 |
| raw, group votes | .062 / .391 / .113 / .039 | .19 / .06 / .18 / .27 |

## Reading
1. **Without z the ranking is weaker than the recipe.** Within-AUC drops by .003–.020. Answer AUC rises only for
   Qwen-7B. Under GAP, PRMScore is the same as AUTO.
2. **Without z the count estimate breaks.**
   - L-SML forms only 4 groups. The raw PRM falls into one group with 6 entropy channels in all 4 PRMs, so it has no
     vote of its own.
   - With 4 group votes the spectral estimate of the error rate swings between .04 and .39.
   - With 17 votes it is steadier (.12–.15), but it under-estimates the error rate and the voters' sensitivity.
3. **So z and raw do different jobs.**
   - The z-scored inputs separate the steps within an answer; this is the ranking and the sharp votes.
   - The raw PRM brings the level of the whole answer.
   - Raw versions of all the channels do not replace the z inputs. Each signal is needed once, in its own form.

Caveats: PRMBench development data. The raw transform is a global rank-normal; another global transform could behave
differently.

Files: `PROTOCOL.json`, `run.py`, `plot.py`, `RESULTS.json`, `01_all_variants.png`, `run.log`.

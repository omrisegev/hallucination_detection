# Confirmation on Socratic: count from raw PRM votes (2026-11-03)

Protocol frozen before any Socratic score: `PROTOCOL.json`. Code: `confirm.py`, chart `plot.py` ->
`01_socratic_confirmation.png`. CPU, 6 s. Method unchanged from `raw_prm_count_v1` control 1; nothing tuned on Socratic.
Raw vote on Socratic: the PRM's error probability > 0.5. Bootstrap over source problems (1,773 groups). Parity: the
same script reproduces PRMBench (GAP 70.97, primary 72.15).

PRMScore minus GAP on the same ranking (95% CI):

| count source | PRMBench (development) | Socratic (confirmation) |
|---|---|---|
| GAP | 70.97 | 67.41 |
| Spectral, 8 GAP votes | +0.74 [+0.40, +1.11] | +1.04 [+0.55, +1.53] |
| **4 raw PRM + 4 TELE GAP (primary)** | **+1.18 [+0.84, +1.54]** | **+1.29 [+0.77, +1.81]** |
| 4 raw + 8 GAP votes (secondary) | +1.40 [+1.04, +1.76] | +4.34 [+3.81, +4.88] |
| 4 raw PRM votes only (secondary) | -0.24 [-0.68, +0.18] | +3.84 [+3.24, +4.46] |
| true count (ceiling, labels) | +5.18 | +8.55 |

Spearman(sum p, true count) on Socratic: spectral 8 .133, primary .237, 4 raw + 8 GAP .352, 4 raw only .462.

## Readings
- S1 (primary beats GAP on Socratic, CI above 0): **met**, +1.29.
- S2 (primary beats spectral 8 GAP votes on Socratic): **not met**, +0.25 [-0.06, +0.55].

## Reading
1. The primary method replicates against GAP on a second benchmark with the same size of gain (+1.2 / +1.3).
2. On Socratic the raw PRM votes are much more informative about the count than on PRMBench (Spearman .46 alone).
   Mixing them with the TELE GAP votes dilutes them there; the variants that give the raw PRM votes more weight win by
   +3.8 to +4.3. On PRMBench the same variants are the weakest (raw only) or about equal. Which mix is best depends on
   the benchmark, so only the primary is confirmed; the secondary Socratic numbers are not a confirmed method.
3. A plausible reason: on Socratic the PRMs are strong (they beat every label-free fusion in earlier stages), and its
   errors cluster by step position, which the PRMs' raw probabilities follow. Not tested here.

Caveats: Socratic was used in earlier development stages of the project (not for this count method). Socratic is
error-dense (34% of steps). PURE flags half of all Socratic steps under the 0.5 rule.

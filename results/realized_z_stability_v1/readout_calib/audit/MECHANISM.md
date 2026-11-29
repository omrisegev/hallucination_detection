# Why better single-channel AUCs gave a worse fused score (readout calibration, 2026-11-29)

Scope: `results/realized_z_stability_v1/readout_calib/`, three arms: Top10 (method of record), global `mean`, per-channel readouts.
Same pipeline as `fusion.py` (raw16, then R0, then L-SML fit on the pool, then GAP). Parity is exact: PRMB test 68.05 / 63.65 / 67.45, PB test SLA 38.69 / 34.07 / 37.75.
Populations: PRMBench C test and dev, ProcessBench C test and dev (all answers, as in FUSION.json). No experiment files were edited.
Scripts: `/tmp/claude-0/-home-user/364e036e-cd9c-55ee-94c0-42c86a583319/scratchpad/audit_mech/` (`build.py`, `analyse*.py`, outputs `ANALYSIS*.json`).

## Plain explanation

**What failed.** The readout choice was made with an AUC that **controls for step position and step length**. GAP does not work that way: it ranks steps **inside one answer**, and inside an answer, **longer steps are more often the error**. Length alone, z-scored within the answer, has a within-answer AUC of .62 on PRMBench and .69 on ProcessBench (first error against all other steps).
- Top10 averages the 10 largest token values, so it grows with the number of tokens in the step. Each Top10 channel therefore carries this length cue. The fused Top10 score correlates **+.43 (PRMB) / +.71 (PB)** with within-answer step length.
- `mean` readouts do not grow with token count. On PRMB the length correlation becomes negative (q15_H1 goes from +.17 to −.34). The fused score's length correlation drops to **−.24 (global) / +.04 (per-channel)** on PRMB and to **+.17 / +.36** on PB.
- The selection metric could not see this, because it stratifies by length. So **the "AUC gain" was measured exactly where the lost signal is invisible.** On the within-answer ranking that GAP uses, the strong channels lost much more than the stratified AUC showed. Mean oriented within-answer AUC of the 6 strong token channels on PRMB test: **.735, then .678 (global) / .713 (per-channel)**.

**Did the weighting change? Yes, in three ways, but on PRMB it is the smaller part of the loss.**
- Weight moved to the weak channels and away from the step-level channels.
  - PRMB test, share of total |weight|: the weak five (energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0) went from **.156 to .263 / .249**.
  - The digit channels fell from **.163 to .051 / .100**.
  - The 6 strong token channels stayed at about .50–.55.
- Signs flipped. With Top10, energy_innovation and top50_js had small **wrong-direction** positive weights (+.011, +.013), but L-SML had parked them in an isolated group with cross weight .075, so they barely mattered. With the new readouts they get large **negative** weights (−.08 to −.10), which is the correct direction, and they are merged into the strong groups. One wrong sign remains: per-channel top15_turnover gets +.034 while its within-answer AUC is .441.
- The weights stopped tracking accuracy. The Spearman correlation between |L-SML weight| and |within-answer AUC − .5| over the 16 channels fell from **.88 to .24 (global) / .59 (per-channel)** on PRMB test (dev: .73 to .05 / .45).
  - Cause: the new readouts create strong **conditional** correlations, measured within clean steps:
    - energy_level vs energy_innovation: −.10 under Top10, **−.82** under the mean readout;
    - logprob_margin vs top50_js: −.03 under Top10, **−.61** under the per-channel readouts.
  - L-SML treats covariance between views as shared label signal. It reads these correlations as accuracy and upweights the pair.

**Which component explains the drop (PRMB test, PRMScore, Top10 = 68.05):**

| | global | per-channel |
|---|---|---|
| As run (new weights, new readouts) | 63.65 | 67.45 |
| Top10 weights on the new readouts (readout effect only) | 64.60 | 67.89 |
| New weights on the Top10 readouts (weight effect only) | 67.70 | 68.33 |
| Equal weights on the new readouts | 65.37 | 67.58 |
| Length/position removed from the fused score (Top10 under the same removal = 66.34) | 65.15 (−1.2) | 66.22 (−0.1) |

- Global arm: the drop is mostly the **readout values**: −3.5 with Top10 weights, against −0.35 from the weights alone. Most of it is the lost length cue: after removing length and position linearly, the −4.4 gap shrinks to −1.2.
- Per-channel arm: the −0.6 drop (CI includes 0) is too small to assign. Each component moves the score by less than 1 point.
- **The L-SML failure mode is real but appears when the strong channels switch together.** On PRMB test, switching any **single** channel to its new readout never costs more than −0.07 (range 67.98–68.73). Switching the 6 strong channels to `mean` together gives **59.34 with L-SML but 67.94 with equal weights**; dev agrees (59.72 vs 67.47). Together, their shared negative length component becomes one large dependent block. L-SML gives that block weight, and the fused score points toward short steps (fused length correlation −.47).
- ProcessBench test: the drop survives length removal (32.86 vs 29.50 / 29.92), so PB ranking is worse beyond length. The new weights also hurt in the global arm (top10 weights on the new readout: 37.22). PB differences have about ±3.5 point CIs (FUSION.json), so treat PB as a secondary check.

**GAP stage: the main cause is worse ranking, not a different flag count.** If the new ranking is given the Top10 per-answer flag counts, it does *worse* (PRMB 62.98 / 66.57; PB 32.03 / 35.03). If the Top10 ranking is given the new counts, the loss is small (PRMB 66.88 / 67.71; PB 39.33 / 40.64). Mean k is almost unchanged (PRMB 2.43 vs 2.48 / 2.40), although k differs on 62–70% of answers.

**One sentence for Omri:** each channel's AUC rose only on a length-controlled metric; the within-answer ranking that GAP uses lost the step-length cue Top10 carried. The new readouts also created strong conditional correlations, which L-SML read as accuracy, so weight moved to the weak and paired channels and away from the digit/step channels.

## Supporting tables (test side unless marked; dev agrees in direction)

### 1. L-SML weights and signs (PRMB test; effective weight = W × column sd, as a share of total |W|)

| channel | Top10 w | global w | per-ch w | within-AUC R0 Top10 → global / per-ch (>.5 = higher on wrong step) |
|---|---|---|---|---|
| q15_H1 | +.098 | +.096 | +.085 | .742 → .681 / .681 |
| q15_VE1 | +.105 | +.091 | +.088 | .740 → .673 / .736 |
| chosen_surprisal | +.067 | +.089 | +.076 | .727 → .672 / .727 |
| logprob_margin | +.089 | +.091 | +.081 | .723 → .664 / .664 |
| true_tail50 | +.086 | +.089 | +.075 | .732 → .688 / .728 |
| energy_level | +.105 | +.100 | +.097 | .744 → .690 / .744 |
| energy_innovation | **+.011 (sign conflict)** | −.097 | −.083 | .406 → .299 / .299 |
| top15_turnover | +.012 | −.045 | **+.034 (sign conflict)** | .594 → .441 / .441 |
| top50_js | **+.013 (sign conflict)** | −.045 | −.074 | .435 → .374 / .319 |
| dominant_freq16 | +.050 | +.029 | +.024 | .580 → .511 / .511 |
| bocpd_p0 | +.070 | +.047 | +.034 | .665 → .623 / .628 |
| realized_z / drv | +.062 / +.070 | +.066 / +.066 | +.070 / +.079 | unchanged (.598 / .715) |
| 3 digit channels | about +.054 each | about +.017 each | about +.033 each | unchanged (.68–.71) |

| | Top10 | global | per-channel |
|---|---|---|---|
| groups K (PRMB) | 7: weak trio isolated, cross weight .075 | 6: energy_innovation inside [q15_VE1, energy_level, bocpd_p0] with −.56 | 6: top50_js inside [q15_H1, logprob_margin, true_tail50] with −.47 |
| groups K (PB) | 4 | 7 (negative cross weight on [top15, js]) | 6 (negative cross weight on [top15, js]) |
| weight share strong6 / weak5 / step5 / digits (PRMB) | .55 / .16 / .30 / .16 | .56 / .26 / .18 / .05 | .50 / .25 / .25 / .10 |
| weight share strong6 / weak5 / step5 (PB) | .44 / .22 / .34 | .46 / .28 / .27 | .42 / .30 / .28 |
| Spearman of \|w\| vs \|within-AUC − .5\| (PRMB) | .88 | .24 | .59 |

- PB sign check (stratified R0 AUC, because PB within-answer "first error vs earlier steps" is perfectly confounded by position): with Top10, all three of energy_innovation, top15_turnover and top50_js have positive weights while their AUCs are .47–.49 (near null). The new arms have no sign conflicts.

### 2. Does the gain survive answer-z? (mean oriented AUC over 11 token channels)

| | raw stratified (selection metric) | R0 stratified | R0 within-answer | strong6 within | weak5 within |
|---|---|---|---|---|---|
| PRMB Top10 | .704 | .682 | .656 | .735 | .562 |
| PRMB global | .719 | .697 | .644 | .678 | .604 |
| PRMB per-ch | .730 | .706 | .669 | .713 | .616 |
| PB Top10 | .646 | .590 | .589 | .665 | .499 |
| PB global | .666 | .602 | .570 | .592 | .543 |
| PB per-ch | .680 | .609 | .596 | .636 | .548 |

- The gain survives answer-z on the **stratified** metric, but not on the **within-answer** metric that GAP uses. Global loses within-answer AUC on both benchmarks. Per-channel gains only +.01, all from the weak five, while the strong six lose .02–.03.
- PB within-answer = first error against all other steps in the answer.

### 3. Correlation structure (R0 columns)

| PRMB test | Top10 | global | per-ch |
|---|---|---|---|
| mean \|r\| among 11 token channels | .331 | .378 | .342 |
| same, within clean steps only (Spearman) | .332 | .381 | .343 |
| mean \|r\| token vs step5 | .214 | .145 | .186 |
| mean \|corr\| token channel vs within-answer length | .348 | .230 | .221 |
| mean \|corr\| token channel vs within-answer position | .147 | .185 | .174 |

- Largest new conditional (clean-step) correlations:
  - PRMB: energy_level–energy_innovation −.10 → −.82; logprob_margin–energy_innovation .03 → −.53; logprob_margin–top50_js −.03 → −.61.
  - PB: logprob_margin–top50_js .26 → −.64.
- These pairs break the conditional independence L-SML assumes, and they decide its new grouping and weights.
- Global readouts also make the token channels more redundant with each other and less aligned with the step-level channels. That is why the digit group's cross weight drops (.34 → .11).

### 4. Fused score and GAP

| | PRMB within | PRMB strat | PRMScore | TPR / FPR (error flags) | flag rate | PB within (vs all steps) | PB SLA | k=1 SLA |
|---|---|---|---|---|---|---|---|---|
| Top10 | .794 | .823 | 68.05 | 49.9 / 11.9 | 18.1 | .729 | 38.69 | 40.13 |
| global | .736 | .805 | 63.65 | 43.7 / 14.3 | 18.4 | .639 | 34.07 | 30.85 |
| per-ch | .775 | .821 | 67.45 | 49.2 / 12.3 | 17.9 | .667 | 37.75 | 33.20 |

- Caveat on PB: within-answer AUC computed as "first error vs earlier steps" *rose* (.767 → .826 / .827), but that metric only rewards position, since the error is always the last step in the comparison. The new readouts correlate more with position (fused +.15 → +.20 to +.25). Against later steps, the first error now ranks worse: .719 → .551 / .590. GAP then flags later steps, so SLA falls.

| GAP decomposition | PRMB global | PRMB per-ch | PB global | PB per-ch |
|---|---|---|---|---|
| as run | 63.65 | 67.45 | 34.07 | 37.75 |
| new ranking, Top10 counts | 62.98 | 66.57 | 32.03 | 35.03 |
| Top10 ranking, new counts | 66.88 | 67.71 | 39.33 | 40.64 |
| share of answers with the same k | 30% | 38% | 38% | 43% |

### 5. Oracle and component checks

| PRMB test PRMScore | Top10 | global | per-ch |
|---|---|---|---|
| L-SML (as run) | 68.05 | 63.65 | 67.45 |
| equal weights, own L-SML signs | 67.05 | 65.37 | 67.58 |
| equal weights, label signs (oracle) | 68.48 | 65.37 | 67.31 |
| L-SML with the Top10 partition fixed | 68.05 | 63.45 | 67.31 |
| Top10 W on this readout | 68.05 | 64.60 | 67.89 |
| this W on the Top10 readout | 68.05 | 67.70 | 68.33 |

- Fixing the Top10 grouping does not rescue the new arms, so grouping alone is not the cause.
- L-SML beats equal weights by +1.0 on Top10 but loses to equal on the new readouts (−1.7 global, −0.1 per-channel).
- Swaps from Top10 (PRMB test / PB test SLA):
  - every single-channel swap: 67.98–68.73 / 37.6–40.3;
  - weak5 to per-channel choice: 68.04 / 39.50;
  - strong6 to per-channel choice: 67.42 / 40.49;
  - strong6 to `mean`: **59.34** / 34.49, against **67.94** / 40.67 with equal weights on the same readouts.
- Dev check (PRMB / PB): as run 68.33, 63.58, 66.93 / 38.23, 35.52, 40.27. Equal weights 67.32, 65.26, 67.44. Top10 W on the new readouts 64.70 / 67.61 (PRMB). Strong6 to `mean` 59.72 vs 67.47 equal. Same picture. On PB dev the per-channel arm is +2.0, inside noise.

## Figures

![weights](fig_mech_weights.png)
- Under Top10, the three weak channels have tiny weights pointing the wrong way. Under the new readouts they get the correct, negative sign and become as heavy as a strong channel (about −.08 to −.10 for energy_innovation).
- The digit channels lose most of their weight in the global arm (.055 → .017 each), although their own AUC is unchanged. Only their agreement with the token channels changed.
- The strong six keep about the same weights, so the PRMB loss is not "weight left the strong channels". Their values changed: they lost the within-answer length cue.

![oracles](fig_mech_oracles.png)
- PRMB global: with Top10 weights the new readouts still score 64.6, while new weights on the Top10 readouts score 67.7. The readout values cause most of the drop.
- After removing length/position from the fused score, the PRMB arms nearly converge (66.3 / 65.2 / 66.2), so the length cue is the main thing lost.
- PB stays lower in both arms after length removal. On PB the weaker ranking is not only length, but the PB effects are inside their bootstrap CIs.

## Implications (not run)
- A readout selection metric for this pipeline should be **within-answer** (what GAP uses), or at least should not stratify away a cue the fused score relies on. Otherwise it optimizes the wrong target.
- Any new readout that creates strong conditional correlations between channel pairs (level/innovation) needs a matching check of the fused score, because L-SML reads those correlations as accuracy.

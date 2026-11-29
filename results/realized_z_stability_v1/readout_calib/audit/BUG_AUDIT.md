# Bug audit: readout calibration (results/realized_z_stability_v1/readout_calib/), 2026-11-29

Scope: calib.py, select.py, fusion.py, CALIB.json, SELECTION.json, FUSION.json against ssl_data / ssl_lib / ssl_stages / run_analysis.
Check scripts: /tmp/claude-0/-home-user/364e036e-cd9c-55ee-94c0-42c86a583319/scratchpad/audit_bugs/a1.py ... a5.py (experiment files not modified).
All real numbers below: test side; PB test 1126 erroneous answers (983 with >=1 step before the error), PRMB test 3009 erroneous answers (2923 with a prior step).

**Verdict: I found no code bug that explains the drop.** The premise "every channel improved" is false. The selection quantity is also not the quantity the fusion uses.

## Checks

| check | result | evidence |
|---|---|---|
| raw_with column c vs channel name | OK | SELECTION per_channel_choice key order == ssl_lib.TOK11 == tok_names (True) |
| candidate(P,c,'top10') == readout(P)[:,c] | OK (float32 noise) | max abs diff 9.5e-7, both benches. PRMB C has 0 empty steps, so the empty-fill path is not used. Re-running per-channel with the stored top10 for the two top10 channels gives the same 67.45 / 37.75 |
| stats column mapping (mean/median/p90 -> hard[:,:,1..3]) | OK | stat_names = ['top10','mean','median','p90'] (extract_steps.py STATS). p90>=median on 100% of steps, top10>=mean on 100% |
| `top` sorted descending, NaN padded, topN = nanmean of first N | OK | 0 order violations. nanmean(top[:10]) == stored top10 (diff 9.5e-7). 0 NaN on non-empty steps. Steps with fewer than N tokens: <10 tokens 0.4% (PB), 6.6% (PRMB); <20 tokens 4.6% / 36.5%. nanmean then averages fewer tokens, which is correct. K=48 caps only top-N with N>48 (none used) |
| first-wrong index / local index | OK | first_wrong equals an independent recomputation from wrong_step (PB) and err (PRMB) on all answers. PB gold index mapped to local index in load_pool. PB has 0 empty steps |
| stratified AUC implementation | OK | sklearn per-stratum re-implementation differs by <=2.2e-16. Strata cover 1122/1126 (PB) and 3009/3009 (PRMB) positives |
| leakage / dev-test mixing | none found | the choice uses only synthetic V6-V8 dev answers (sidecar side = parent side, asserted). Real labels only score the choice. Only the ntok tercile edges use the whole real pool (all sides), and they need no labels |
| FUSION parity | OK | reproduced 68.05 / 67.45 / 63.65 (PRMB) and 38.69 / 37.75 / 34.07 (PB) exactly |
| "every channel improved" | **FALSE** | see the table below. With the sign-free AUC, 4 channels fall on PRMB and 5 on PB. 2 more are unchanged (top10 kept) |
| orientation sign (synthetic top10) vs real | **inconsistent for top15_turnover** | the synthetic sign is -1, but on real data top10 has raw AUC .567 (PRMB) and .505 (PB). The oriented score .433->.526 on PRMB, counted as a +.093 gain, is a magnitude drop: \|AUC-.5\| goes from .067 to .026. L-SML is sign-free, so it sees the loss |
| selection quantity vs fusion quantity | **mismatch** | selection: cross-answer AUC on raw values. Fusion: R0 (per-answer z), then GAP within each answer. Within-answer AUC falls for several picks (table) |

Per-channel real test AUC. Values are raw (unoriented) AUCs, top10 -> chosen readout. "Within" = first wrong step vs earlier steps of the same answer.

| channel | pick | PB raw strat | PB within | PRMB raw strat | PRMB R0 strat | PRMB within |
|---|---|---|---|---|---|---|
| q15_H1 | mean | .764->.759 | .741->.739 | .804->.793 | .768->.751 | **.817->.770** |
| q15_VE1 | top5 | .771->.763 | **.800->.775** | .759->.759 | .751->.745 | .792->.784 |
| logprob_margin | mean | .750->.739 | .701->.785 | .772->.767 | .726->.735 | .769->.746 |
| true_tail50 | top5 | .732->.728 | .774->.756 | .792->.793 | .782->.785 | .826->.819 |
| energy_innovation | mean | .437->.368 | .422->.348 | .304->.241 | .316->.241 | .349->.242 |
| top15_turnover | mean | .505->.498 | .506->.387 | **.567->.474** | .571->.475 | **.599->.453** |
| top50_js | median | .458->.322 | .404->.165 | .321->.252 | .444->.307 | .352->.219 |
| dominant_freq16 | mean | .512->.547 | .551->.556 | .549->.557 | .558->.528 | **.592->.526** |
| bocpd_p0 | p90 | .573->.724 | **.648->.587** | .656->.718 | .686->.687 | **.714->.668** |

Mean over 11 channels, PRMB test:
- oriented by the synthetic sign: .704 -> .730 (as reported);
- sign-free cross-answer AUC: .717 -> .730;
- sign-free within-answer AUC: .726 -> .726 (no gain).

PB test: sign-free within-answer AUC .659 -> .695.

## Why the fused score falls (re-measured, not a bug)
1. **The weak channels are anti-oriented in the top10 arm.** In the method of record, L-SML gives positive weights to energy_innovation, top15_turnover and top50_js: +.19/+.20/+.22 (PB), +.04/+.04/+.05 (PRMB). Their AUCs are below .5, so these weights point the wrong way. With the chosen readouts these weights turn negative (-.36/-.26/-.26 PB). The fuser therefore already used these channels in a strange way, and their single-channel "gain" does not translate one-to-one into a fused gain.
2. **The grouping is non-additive and unstable.** Swapping any single channel alone *raises* the fused score:
   - PRMB 68.24-68.73 vs 68.05, for each of the 9 swaps;
   - PB 38.15-39.88 vs 38.69, for 7 of 9 swaps.

   Cumulative swaps oscillate within about ±1 point (PRMB 67.4-68.6, PB 37.8-40.5). The L-SML group count also changes: PRMB K 7->6->4->6, PB K 4->6. The final -0.60 (CI [-1.26,+0.03]) sits inside this oscillation.
3. **The objectives differ (PB).** The selection AUC uses only steps *before* the first error as negatives. The per-channel arm raises the fused within-answer AUC (.767 -> .827) but moves the first flagged step later: late predictions .284 -> .429, early .357 -> .230, exact .359 -> .341. Steps after the error now outrank the first error, and the selection metric never sees those steps.
4. **PRMB:** the fused within-answer AUC falls .853 -> .841 and the pooled wrong-vs-clean AUC falls .750 -> .738, consistent with the within-answer losses in the table above (q15_H1, top15_turnover, dominant_freq16, bocpd_p0).

## Confirmed bugs
- None in the code paths checked: indexing, column mapping, sorting/NaN, strata, labels, parity.
- Reporting/method defects, not code defects:
  - (a) "every channel improved" is wrong. The README says the gains come from the weak channels, but 4-5 channels fall on the sign-free AUC, and 7 fall on the PRMB within-answer AUC.
  - (b) The synthetic top10 sign disagrees with the real direction for top15_turnover. Its +.093 "gain" is a magnitude loss (.067 -> .026). Re-measured, the PRMB mean gain shrinks from +.026 (oriented) to +.013 (sign-free) and to .000 (within-answer).
  - (c) The selection criterion (cross-answer raw AUC vs earlier steps) is not aligned with the R0 + GAP fusion, which ranks within an answer and is also hurt by steps after the error.

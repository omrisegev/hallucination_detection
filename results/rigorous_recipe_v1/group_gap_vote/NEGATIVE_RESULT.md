# Negative result: the group vote as GAP on the group's continuous score (GV) instead of the majority of member votes

**Hypothesis (one sentence):** Each group already has a continuous score that the ranking uses. Voting with GAP on that score, instead of taking the majority of the members' GAP votes, would make the ranking side and the vote side consistent and remove the even-group tie, and so improve C10.

**Name:** GV is **C13** from now on. Omri decided on 2026-11-06 to carry both C10 and C13 into stages 3-4, despite this loss; the votes are better and the tie convention is gone. GV_PRM is a record only.
**Date / step:** 2026-11-06, Step 508 (Omri's proposal).

**Benchmark / population:** C10's evaluation rows.
- PRMBench: 4 PRMs × R1, plus R0 as a bridge. True step error rate .158.
- Socratic: 4 PRMs × R0. True step error rate .343.
- Paired bootstrap, 2000 draws.

## Arms compared

PRMScore difference from C10, ordered Qwen-7B / Qwen-72B / PURE / RLHFlow (`RESULTS.json`). ProcessBench is out of scope, so Socratic takes its column.

| arm | what it is | PRMBench R1 | Socratic R0 | vs reference |
|---|---|---|---|---|
| reference: C10, min k = 0 | majority of member GAP votes | 71.47, 73.06, 69.93, 67.20 | 72.69, 60.14, 67.38, 55.87 | — |
| simple control: AUTO+GAP | the advisors' reference | 69.87, 70.18, 69.06, 65.92 | 65.48, 60.41, 63.45, 57.66 | — |
| GV | every group votes GAP(own score) | −0.53, −1.66, −0.41, −1.50 | −3.60, −0.27, −0.16, −13.24 | significant: 0 wins / 9 losses / 3 n.s. over 12 cell-representations incl. PRMBench R0 |
| GV_PRM | GV, but the PRM group keeps the majority | −0.45, −1.53, −0.65, −0.52 | −4.12, −1.22, −0.34, −13.54 | significant: 0 wins / 7 losses / 5 n.s. over the same 12 |

## Three plausible reasons it failed

1. **The cross-group estimator turns better votes into overcounting.**
   - **The votes are better:** the Youden J of the group vote rises in 58 of 66 groups (labelled diagnostic).
   - **But they flag more:** the vote rate also rises, from .12–.15 to about .20 of steps on PRMBench R1.
   - **So the count rises with it:** the estimated prevalence goes to .20–.22 (true .158), and flags per error go from 0.81–1.19 to 1.27–1.41.
   - **The decomposition (`DECOMPOSE.json`) places the PRMBench loss in the count:**
     - GV ranking with C10's k: +0.01, −0.26, +0.07, −0.50;
     - C10 ranking with GV's k: −0.59, −1.46, −0.60, −1.24.
   - **Same mechanism as C12:** the prevalence estimate follows the vote rate.
2. **On Socratic, the PRM group's relative advantage disappears.**
   - The other groups' votes improve as well, so the PRM group's cross weight falls (Qwen-7B: 3.53 to 1.40).
   - The PRM is the strongest signal there, so the ranking loses: GV ranking with C10's k gives −3.55.
3. **Socratic RLHFlow switches label again.** The prevalence estimate is .614 and three cross weights are negative. This is the open label-switch weakness of C10's cross fit (Step 506), not a property of the vote.

## Verdict
- [ ] closes the DIRECTION (the idea cannot work under this access/contract)
- [x] closes this IMPLEMENTATION only (roster, lambda, readout, bank); the idea stays open

GV is better founded and gives better votes. It fails only with the current count rule, k = round(Σ posterior), whose estimate follows the vote rate.

## What would reopen it

A count or decision rule that does not track the vote rate: the stage-4 global plug-in threshold on a calibrated posterior, or the isotonic projection onto the ranking. Test GV against C10 under the same stage-4 rule. A variant that applies GV only to two-member groups, where the tie convention bites, is also untested.

**Source files:** `run.py`, `decompose.py`, `plot.py`, `RESULTS.json`, `DECOMPOSE.json`, `run.log`, `01_vs_c10.png`, `02_model_fit.png`, `03_group_votes_labelled.png`.

These come from `python run.py` and `python decompose.py`, checked on 12/12 cell-representations, with C10 parity asserted 12/12.

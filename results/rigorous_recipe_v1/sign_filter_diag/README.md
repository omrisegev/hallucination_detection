# Sign-filter diagnostic (2026-11-08)

Labelled diagnostic on development data. It is not a candidate and changes nothing in the frozen C4.U
(`frozen_c4u/`). `run.py` asserts rank and flags bitwise equal to `c4u()` in all 8 cells. A second parity check:
dropping by the Step-515 refit test reproduces Step 515's −6.37 on Socratic Qwen-7B.

**Questions (Omri).**
1. Why is the telemetry weaker on Socratic for the PRMs other than Qwen-7B? Is it the label-free sign or the signal?
2. Can a label-free condition filter out the members we are unsure of, and does dropping them help?
   - Conditions tried: PRM vs majority disagreement, PRM vs C4 sign, unidentified sign (fixed s / refit s), C10 flip,
     C9 non-rank-one entry, sign driven by position, |corr with s| < .05.

**Definition.** A member is *wrong-signed* when its within-AUC under the recipe's C4 sign is below .5. Labels are used
only for this definition and for scoring. "Position-neutral" means that x and s are residualized on a cubic in relative
step position.

## Results (`MEMBERS.csv`, `ARMS.csv`, `RESULTS.json`; 128 telemetry members = 16 channels × 8 cells)

**Q1. Mostly weaker signal, not wrong signs.**
- **Median telemetry within-AUC, Socratic:** Qwen-7B .683, Qwen-72B .637, PURE .634, RLHFlow .574.
- **Position-neutral, same order:** .650 / .585 / .617 / .576. The gap to Qwen-7B stays.
- **Wrong-signed members:** 16 in all. They are 0–2 per PRMBench cell and 2–5 per Socratic cell (Qwen-7B has 3).
  - They are almost all change channels: energy_innovation, top15_turnover, top50_js, plus realized_z.
  - Position-neutral, they sit at .45–.56. On Socratic their apparent signal, in either direction, is step position.
- **Level and uncertainty channels:** Qwen-7B keeps .66–.77, while the others drop. Examples:
  - energy_level is .53 on Qwen-72B;
  - every channel is .55–.61 on RLHFlow.

**Q2. No condition filters well, and even the labelled oracle does not help consistently.**
- **PRM vs C4 sign disagreement:**
  - It catches 15 of the 16 wrong-signed members.
  - It also flags 14 others, 7 of them informative (≥ .55).
  - The PRMScore effect of dropping what it flags is in the table below.
- **The other conditions** catch 0–1 of the 16. What they flag is mostly informative (median within-AUC about .60),
  as in Step 515.

PRMScore minus C4.U (full data, no CI). Columns: Qwen-7B / Qwen-72B / PURE / RLHFlow.

| Arm | PRMBench | Socratic |
|---|---|---|
| Labelled oracle: drop the wrong-signed | 0 / −0.70 / −0.19 / 0 | −2.23 / +4.84 / +0.53 / −2.01 |
| Labelled oracle: flip the wrong-signed | 0 / −0.41 / −0.52 / 0 | +0.41 / +5.97 / −0.34 / +1.41 |
| Drop on PRM vs C4 sign disagreement | −0.16 / −0.70 / −0.19 / −0.51 | −3.06 / +6.17 / +0.91 / −4.53 |
| Drop on C10 flip | +0.18 / −0.26 / 0 / −0.56 | +0.87 / 0 / 0 / +1.23 |

Only Socratic Qwen-72B gains much. Even there, C4.U plus the gain (66.6) stays far below the PRM alone, which is
about 11.8 above C4.U (Step 512).

**Caveats.**
- All 8 cells are development data, inspected repeatedly.
- In-sample, full data only, no refit CI.
- The conditions were chosen after Step 515.

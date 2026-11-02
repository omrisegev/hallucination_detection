# Stage A: error count from the PRMs' raw scores (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `raw_count.py`, chart `plot.py` -> `01_raw_prm_count.png`. CPU, 35 s.
PRMBench. Ranking unchanged (L-SML on the 8 GAP votes); only the per-answer count changes. Raw PRM vote = each PRM's
own decision (reward < 0.5), one global threshold, no per-answer z-score. Parity: GAP 70.97, spectral-8 + rounded sum
71.72 reproduce.

| count source (rounded sum of the posterior) | PRMScore | vs GAP (95% CI) | vs spectral 8 GAP votes | flags / answer (true 2.12) | Spearman(sum p, true count) |
|---|---|---|---|---|---|
| GAP | 70.97 | | | 2.17 | |
| Spectral, 8 GAP votes | 71.72 | +0.74 [+0.40, +1.11] | | 2.55 | .156 |
| **Spectral, 4 raw PRM votes (primary)** | 70.73 | -0.24 [-0.68, +0.18] | -0.98 [-1.40, -0.57] | 1.65 | .111 |
| DS-EM, 4 raw PRM votes | 70.73 | -0.24 [-0.68, +0.18] | -0.98 | 1.66 | .117 |
| Majority (>= 2 of 4 raw votes) | 70.78 | -0.20 [-0.64, +0.21] | -0.94 | 1.73 | |
| **Spectral, 4 raw + 8 GAP votes (secondary)** | **72.37** | **+1.40 [+1.04, +1.76]** | **+0.65 [+0.40, +0.90]** | 2.60 | **.186** |

Mode and the global expected-PRMScore threshold on the 4-raw spectral posterior: 70.71 (same as the rounded sum).

## Predeclared readings
- A1 (4 raw votes beat spectral 8): **not met**, -0.98.
- A2 (4 raw votes beat GAP): **not met**, -0.24, CI includes 0.
- A3 (Spearman above .156): **not met**, .111.
- The secondary arm declared in the protocol, 4 raw + 8 GAP votes, beats both GAP and spectral 8 with CIs above 0.

## Reading
1. Raw PRM votes alone under-count (1.65 vs 2.12): the PRMs flag few steps (true sensitivity .18-.39), and the
   spectral fit takes them as much more sensitive (.38-.82) and the error rate as .089 (true .14), because the 4 PRMs
   agree with each other more than conditional independence allows.
2. Together with the 8 GAP votes the raw votes help: the count follows the true count better (Spearman .186, the
   highest label-free value so far) and PRMScore is 72.37, 1.40 above GAP. The raw votes add answer-level information;
   the GAP votes keep the count from collapsing.
3. 72.37 is still 3.8 below the true-count ceiling.

Caveats: development data already inspected. The combined arm was declared before scoring, but as secondary, next to a
primary that failed, and on top of a spectral-8 starting point that was chosen post hoc. The native and GAP vote of the
same PRM are dependent. Needs confirmation on other data (e.g. Socratic) before any claim.

Files: `PROTOCOL.json`, `raw_count.py`, `plot.py`, `RESULTS.json`, `01_raw_prm_count.png`, `run.log`.

## Controls: raw information or double counting? (`PROTOCOL_CONTROLS.json`, `controls.py`, `02_controls.png`)

The combined arm counts each PRM twice (GAP vote + raw vote). Three controls, frozen before scoring:

| arm | PRMScore | vs GAP (95% CI) | vs 4 raw + 8 GAP | Spearman(sum p, true count) |
|---|---|---|---|---|
| 4 raw + 8 GAP (PRM counted twice) | 72.37 | +1.40 [+1.04, +1.76] | | .186 |
| Control 1: 4 raw PRM + 4 TELE GAP (raw info, no double count) | 72.15 | +1.18 [+0.84, +1.54] | -0.22 [-0.47, +0.05] | .185 |
| Control 2: 8 GAP + 4 in-answer PRM votes of the same rate (double count, no raw info) | 71.55 | +0.58 [+0.24, +0.92] | -0.81 [-1.05, -0.57] | .158 |
| Control 3: 8 GAP with the PRM GAP votes duplicated (weight only) | 70.15 | -0.82 [-1.24, -0.40] | -2.22 | .124 |

Readings: D1 met (raw votes help without double counting), D2 met (a second in-answer PRM vote does not replace the raw
threshold), D3 not met (weight alone hurts: 70.15 vs 71.72 for spectral 8).

**Reading.** Most of the gain comes from the raw (global-threshold) information, not from counting the PRM twice.
Without double counting (control 1) the count keeps +1.18 of the +1.40 and the same correlation with the true count;
the extra +0.22 from the duplicate PRM vote is not separable from 0. The cleaner arm is control 1: 8 voters, one per
source, the PRM through its raw decision and the telemetry through GAP. Same caveats as above (development data, needs
confirmation on other data).

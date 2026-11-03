# Locking the recipe: CAT34 (17 z + 17 raw) against AUTO18 (raw PRM only), PRMBench (2026-11-03)

Protocol frozen first: `PROTOCOL.json`. Code: `run.py` (CPU, 22 s), chart `plot.py` -> `01_cat34_vs_auto18.png`.

**Inputs.** The CAT34 inputs are the Windows session's bundle, taken from Drive and checked with sha256 (all files
OK). They are saved under `/Users/osegev/Desktop/hd_collection_data/auto_raw_plus_z_bundle`.

**Checks before any score.**
- The row ids, offsets and step labels are identical to ours.
- The 16 z channels match our N16 exactly.
- Parity passes for AUTO and for AUTO18 + spectral group count (`auto18_spectral_v1`) in all 4 PRMs.

PRMScore minus AUTO+GAP. Order in each cell: Qwen-7B / Qwen-72B / PURE / RLHFlow. **Bold** = CI above 0.

| arm | PRMScore | − AUTO+GAP |
|---|---|---|
| AUTO+GAP | 69.87 / 70.18 / 69.06 / 65.92 | |
| AUTO18 + GAP | 70.80 / 71.82 / 69.65 / 66.41 | **+0.93 / +1.65 / +0.58 / +0.49** |
| **AUTO18 + spectral group count** | **71.33 / 71.97 / 69.57 / 66.69** | **+1.47 / +1.79 / +0.51 / +0.76** |
| CAT34 + GAP | 70.55 / 70.86 / 68.88 / 66.78 | **+0.68 / +0.68** / −0.18 / **+0.86** |
| CAT34 + spectral group count | 70.65 / 71.38 / 68.77 / 66.90 | **+0.79 / +1.20** / −0.30 / **+0.98** |

CAT34 + count minus AUTO18 + count: −0.68 [−1.04, −0.32] / −0.59 [−0.87, −0.31] / −0.81 [−1.14, −0.47] /
+0.21 [−0.13, +0.57].

## Predeclared readings
- **L1** (CAT34 + GAP beats AUTO + GAP in at least 3/4): **met, 3/4.** This replicates the Windows result under GAP.
- **L2** (CAT34 + count beats AUTO18 + count in at least 3/4; it decides the recipe): **not met, 0/4.**
- **L3** (CAT34 + count beats AUTO + GAP in at least 3/4): **met, 3/4.**

**The locked recipe is therefore AUTO18 + spectral group count** (`RECIPE.md`).

## Reading
1. **The answer-level information comes mainly from the raw PRM.**
   - Adding the 16 raw telemetry channels on top of the raw PRM does not help. It loses 0.6–0.8 points in 3/4 PRMs.
   - L-SML pairs each raw channel with its z twin in 15–17 of 17 cases. The raw telemetry therefore mostly adds weight
     to the telemetry groups, which dilutes the PRM's share.
2. **Answer-level AUC rises with CAT34 only for Qwen-7B** (.619 → .686). For the other three PRMs it stays the same
   or drops. Pooled AUC changes by at most ±.01.
3. **One difference is confounded.** AUTO18 standardizes the raw PRM probability globally: (p − mean)/sd. CAT34 uses
   the rank-normal of logit(1−r). This experiment does not separate the transform from the extra 16 raw channels.

Caveats: development data. Socratic is not run yet; the Windows session is producing its raw channels.

Files: `PROTOCOL.json`, `run.py`, `plot.py`, `RESULTS.json`, `01_cat34_vs_auto18.png`, `run.log`, `RECIPE.md`.

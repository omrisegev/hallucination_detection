# Stage B1 record: every arm fitted and frozen, no label read (dev only, 2026-12-02)

**What happened.**
- `PROTOCOL.md` now carries the orchestrator's decisions of 2026-12-02:
  - trio-only column centering of the head-2 input;
  - the consensus partition, accepted with its known -0.46 disclosed;
  - C vs S1 added to the secondary contrasts;
  - P1 in two rows, the last step and step 1.
- Every arm was then fitted label-free and frozen:
  - at both operating points;
  - together with the cross-fitted arms and the 200 stability refits.
- In the B1 scripts the label loaders were replaced by functions that raise, and `lib.LABELS_READ` stayed empty.
- No F1, PRMScore or hit count exists yet for any new arm.

## Fitted quantities (`B1_ARMS_<bench>.json`, embedded in `FREEZE.json`)

| | PB | PRMB |
| --- | --- | --- |
| consensus partition | 0,1,3,4,5 \| 2,11,12 \| 6,7,8,9,10 \| 13,14,15 (75.5% of resamples) | SynCal's 0,2,3,4 \| 1,5,10 \| 6,7,8 \| 9 \| 11,12 \| 13,14,15 (93%) |
| trio deltas (chosen_surprisal, realized_z, realized_drv) | +0.741, +0.311, +0.865 | +0.597, +0.268, +0.323 |
| C threshold at SynCal's count | 1.4277 (1,143 answers) | 2.0267 (5,444 steps) |
| no ties at any arm's threshold | yes | yes |

- **Weights.** The full 16-channel vectors of every arm are in `B1_ARMS_<bench>.json`.
  - On PB, C's weights are close to S1's. The trio weights are 0.33, 0.22 and 0.34, against SynCal's 0.26, 0.17 and
    0.27.
  - On PRMB, C differs from S2 only by its refit on the centered input.
- **PRMB equalities.** S1 reproduces SynCal's flags exactly on PRMB (asserted).
- **The S2 cross-check.** S2's PB step-0 count (176) equals the Stage A number (asserted).

## Step-0 first flags at SynCal's count (a decision count; no label)

| arm | PB | PRMB |
| --- | --- | --- |
| R1 frozen SynCal | 225 | 95 |
| R2 Step 534 recipe | 144 | 81 |
| **C** | **159** | **80** |
| S1 (no term) | 223 | 95 |
| S2 (frozen weights + term) | 176 | 81 |
| R3 / R3b (mean, with / without term) | 175 / 230 | 118 / 138 |
| P1-last / P1-step1 | 235 / 234 | 105 / 98 |
| P2, 20 random partitions (min, median, max) | 158, 169, 181 | 59, 85, 114 |
| P3, trio noise, 5 seeds | 167-169 | 100 |

- **The secondary operating point** (rule-C recalibration on the archived prefixes).
  - PB: C opens 1,068 answers (135 at step 0), S1 1,087 (204), S2 1,135 (175).
  - PRMB: C flags 5,677 steps (89 at step 0), S1 5,444 (95, SynCal's own tau), S2 5,526 (84).
- **Cross-fit.** In both folds of both benchmarks the free rule chose the consensus partition, so the SynCal refit
  equals S1 exactly.
  - Step-0 first flags: C 159 vs SynCal refit 225 (PB); 79 vs 98 (PRMB).
- **Integrity checks.**
  - Every frozen flag lies inside SynCal's GAP candidates.
  - Every primary arm opens exactly SynCal's count, and so does the combined cross-fit.

## Stability refits (`B1_STABILITY_<bench>.json`)

Full-dev partitions: SynCal's six groups (PB) / SynCal's partition (PRMB) for the free rule; the consensus for C. Ties: none on PB and none for C. On PRMB, 2 of the 200 SynCal-procedure refits (draws 35 and 90) tie at the threshold and open 5,443 steps instead of 5,444; `PROTOCOL.md` discloses this and they are scored as frozen. Scoring of these refits is B2.

| | SynCal procedure (free rule) | C procedure (50-resample consensus + trio term) |
| --- | --- | --- |
| processbench | identical to its full-dev partition 17.5%, mean ARI 0.775, 3 distinct; step-0 first flags 213 / 223 / 227 (5% / 50% / 95%) | identical to its full-dev partition 82.0%, mean ARI 0.937, 3 distinct; step-0 first flags 158 / 159 / 174 (5% / 50% / 95%) |
| prmbench | identical to its full-dev partition 93.5%, mean ARI 0.994, 3 distinct; step-0 first flags 93 / 97 / 103 (5% / 50% / 95%) | identical to its full-dev partition 95.0%, mean ARI 0.995, 3 distinct; step-0 first flags 78 / 81 / 85 (5% / 50% / 95%) |

Trio deltas over the 200 C refits, 5% to 95% (chosen_surprisal, realized_z, realized_drv):

- processbench: +0.707 to +0.775, +0.301 to +0.322, +0.833 to +0.906
- prmbench: +0.546 to +0.639, +0.258 to +0.279, +0.205 to +0.445

## Files and hashes

| file | sha256 |
| --- | --- |
| `FREEZE.json` | `0e2b9df914ec60c594d9484b09ad1d1dfbb7fcad0d35c53b2b93a0a75e1c809c` |
| `PROTOCOL.md` | `de6b01f387c826a2ada4f77c401e52a7799a3268a1af046c250ea0846af2302f` |
| `FROZEN_processbench_dev.npz` | `7f844eddd702c22900e7f5f1b723a906d2c062fb4715eb0deb22e65f189ba506` |
| `FROZEN_processbench_stability.npz` | `9a5e71ed80b12d6c01ae8b3e89f99cfc1ce0fe655016678b520ba79eef880dd5` |
| `B1_ARMS_processbench.json` | `0f149cf6dcc075e7ae2c1577b8a31bf9afa9675bf91527b79f1c33d8d3313ded` |
| `B1_STABILITY_processbench.json` | `e6834df5dd885c75ace16c0e895856a2b9e6bf740f1d5e8a932d0f3420db8ed3` |
| `FROZEN_prmbench_dev.npz` | `bdef7259802d03e352819b8fed723a23b9b76ee0a0c66b2fbfafa6ef839378f7` |
| `FROZEN_prmbench_stability.npz` | `07d2f47222093b24fb641e8f6e679b9fd18823b62c0b795a5240beec3b130d19` |
| `B1_ARMS_prmbench.json` | `ab3acf0ede129ef5d58a8f5286175fe8a33a21a56c7fc3bec2aff1a98c1bed2a` |
| `B1_STABILITY_prmbench.json` | `bb2320bbefd6922cd4d0024a30d2d83e285a332319a72af0cf81612f01c021c5` |

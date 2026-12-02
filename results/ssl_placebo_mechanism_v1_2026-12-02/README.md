# Why a placebo works too: the ProcessBench gain of the corrected global score (dev only, 2026-12-02)

**Answer.** The corrected global score raises ProcessBench dev F1 by +2.24 (43.64 -> 45.87). The gain comes from two
simple changes, and neither needs the position table beyond its step-0 entry:

1. **Fewer first flags on step 0.** SynCal places 225 first flags on step 0, and 49 of them are correct. Only 129 of
   the 1,095 erroneous answers first go wrong there. The three surprise columns score step 0 higher than later steps
   (+0.44), and the table's step-0 entry removes that. A single step-0 penalty, with no table, reproduces this half of
   the gain.
2. **Removing what the three columns held before.** On ProcessBench, the original content of chosen_surprisal,
   realized_z and realized_drv hurts the global score.
   - Setting their weights to 0 in SynCal's head gives +1.10.
   - With SynCal's partition held fixed, the corrected columns give +1.32, and iid noise gives the same +1.32.
   - The noise arms reproduce, in full, the half of the gain that comes from which answers get opened.

Noise in the three columns plus the step-0 penalty does as well as the real table: the difference is -0.19 to +0.39,
and every CI includes 0.

A third factor adds noise to every comparison. The L-SML partition of the global head sits on a near-tie, and any
change to the three columns can flip it. A flip moves F1 by up to about 1 point, but it does not create the gain:
none of 400 bootstrap refits of the original head reaches 44.9.

On PRMBench the three columns carry information.
- The corrected columns beat noise by +0.53 to +0.64, and noise costs -0.42 to -1.46.
- The partition is stable.
- The step-0 penalty is neutral (+0.03).

**Scope.** Dev side only: no test file, test label or test metric was opened. Every F1 and PRMScore uses dev labels.
The arms and controls were designed after the red team saw the dev and test outcomes, so this is development evidence
on already-inspected data. No arm here is a candidate.

## Who did what

Three agents worked in parallel, each in its own folder, without reading the others:

| folder | question | headline |
| --- | --- | --- |
| `factorial/` | content of the three columns vs the re-fitted head-2 weights | content alone +0.97, weights alone +0.74, interaction +0.53. Under SynCal's fixed partition, corrected = noise = +1.32 |
| `partition_stability/` | is the L-SML partition fragile, and are the gains within fit-to-fit variation? | fragile (relative margin 1.5e-4), but refits of the original head stay within 42.77-44.11 F1 |
| `decisions/` | which answers and decisions change, and does a simple confound explain it? | half from opening decisions (+1.12), half from first flags leaving steps 0-1 (+1.12); length and subset ruled out |

## Key numbers (ProcessBench dev, 1,695 answers, count matched to SynCal's 1,143 opened answers)

| arm | F1 | delta vs SynCal [95% CI] | source |
| --- | --- | --- | --- |
| SynCal | 43.64 | - | all three |
| corrected (real table, own refit) | 45.87 | +2.24 [+0.61, +3.87] | all three |
| SynCal weights, three columns set to 0 | 44.74 | +1.10 [-0.51, +2.77] | factorial |
| corrected columns, SynCal's partition | 44.96 | +1.32 [-0.24, +2.76] | factorial, partition_stability |
| noise columns, SynCal's partition (10 draws) | 44.86-45.06 | +1.23 to +1.42 | factorial |
| noise columns, own refit (5 seeds x 2 tables) | 44.90-45.95 | +1.27 to +2.31 | decisions, factorial (redteam_C streams) |
| original score + step-0 penalty | 44.33 | +0.69 [-0.56, +1.97] | decisions |
| noise + step-0 penalty | 45.69-46.27 | +2.05 to +2.63 | decisions |
| original head, 400 bootstrap refits | 42.77-44.11 | none reaches 44.9 | partition_stability |

The step-0 penalty's size is set label-free, to match the real arm's 144 step-0 first flags.

How the +2.24 splits by decision type (decisions, Shapley split over count-keeping hybrids):

| part | delta | noise placebos reproduce |
| --- | --- | --- |
| (a) which answers are opened: 17 more clean answers left unflagged | +1.12 [-0.13, +2.35] | in full (+0.95 to +1.78) |
| (b) answers opened in both arms whose first flag moves off steps 0-1 | +1.12 [+0.06, +2.24] | about half (+0.31 to +0.58) |

## The partition near-tie

- **The rule.** The global head picks the lowest residual among spectral-clustering proposals for K = 2..8.
- **The margin on PB dev.** SynCal's six groups score 25.8808 and the four-group split 25.8846, a gap of 0.0039
  (relative 1.5e-4). The gap's bootstrap sd is 0.091.
- **The four-group split usually wins.** It wins in 76% of bootstrap refits, and it is exactly the partition of the
  real-table arm.
- **The rule does not find the residual minimum.** Merging column 9 (dominant_freq16) into [6,7,8,10] scores 25.7148,
  but the clustering never proposes it.
- **Why a change to three columns regroups the others.** Terms involving the three changed columns make up 21-42% of
  the similarity between every other pair of channels. When those columns become noise, they take cluster slots of
  their own. This regroups the other 13 channels, and column 9's weight falls from 0.184 to 0.03-0.05.
- **PRMBench.** The margin is 6.5e-3, and all 200 clustering seeds agree.

## What this means

- **The recipe's name is about half right on ProcessBench.** One half of the gain is a step-position effect, but it
  needs only "step 0 is special", not the 10-bucket table. The other half removes the three columns' original
  content. That removal is what helps ProcessBench, and removing them hurts PRMBench.
- **The partition near-tie affects more than this recipe.** Any comparison that refits the global head carries up to
  about 1 F1 point of partition luck. Refitting it on a new dataset can flip the partition by chance.
- **Any recipe built from these findings is a new candidate id.** Examples are an explicit step-0 term, or a fixed or
  consensus partition. Each would need its own pre-declared dev protocol with placebo arms, and untouched confirmation
  data.

## What this does not show

- **Why the original columns hurt the ProcessBench opening decision.** This is part (a). It is an association only:
  the three columns' mean |corr| with the other channels drops from 0.278 to 0.153-0.189 in the table arms (real, zero,
  permuted), and to about 0 for noise.
- **Whether the real table adds anything beyond noise plus the step-0 penalty.** The paired difference is -0.19 to
  +0.39, and every CI includes 0.
- **Fixes and test-side behaviour.** No fix was tested, and nothing was run on the test side.

## Independent checks (Claude, own scripts)

These were recomputed from the FROZEN dev arrays and dev labels, outside the agents' code. Scripts are in the session
scratchpad (`verify/check_factorial.py`, `check_margin.py`, `check_decisions.py`). All match the agents:

- 129 of 1,095 erroneous answers first go wrong at step 0.
- First flags at step 0:
  - SynCal: 225 (19.7% of 1,143 opened), of which 49 are hits.
  - Corrected: 144 (12.6%).
- Step-0 flags on answers whose error comes later: 93 (SynCal) and 54 (corrected).
- Clean answers opened at step 0: 83 and 47.
- Clean answers left unflagged: 358 -> 375. Exact first-error hits: 350 -> 371.
- SynCal weights with the three columns set to 0: 44.7391 F1 at k = 1,143, with no tie.
- L-SML residuals through the library with fixed groups: 25.88077 (six groups), 25.88464 (four groups), 25.71484
  (column 9 merged).

## Corrections to the brief

- **The PRMBench permutation claim refers to the test side.** On PRMBench dev, 4 of 20 permuted tables match or beat
  the real table. The "20 of 20" in `RED_TEAM.md` is the test side, as that file says.
- **Two agents avoided `rt_common.labels()`.** It reads every answer's gold label before subsetting, so they took
  their dev labels from the dev replay npz instead.

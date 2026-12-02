# Review of the SynCal experiment day (2026-12-01/02, Steps 532-537)

Omri asked for three things:
- a re-evaluation of the day's experiments for rigor;
- the story of the day;
- a focus on the version with the best ProcessBench (PB) F1 that stays competitive on PRMBench (PRMB), shown against
  SynCal + L-SML + GAP and the earlier versions, in the style of the figures in the last advisor email.

No new experiment ran. The new numbers come from two sources:
- the frozen Step 534 predictions, re-scored on dev and test through Step 534's own scoring code;
- an independent reviewer agent.

## Result in one paragraph

The highest-PB version is **SynCal + position-corrected global score + change-point location**. On the PB test half
(1,705 answers) it scores 45.56 against 43.34 for SynCal: +2.22 [+0.33, +4.21], with 1.3% of draws at or below 0.
On the PRMB test half it scores 68.57 against 68.56: +0.01 [-0.22, +0.23].

Its status is **descriptive and unconfirmed**:
- Step 534 declared it a secondary, descriptive arm.
- Its contrast against SynCal was computed post hoc, in this review.
- The change point had already been scored on this test half on 2026-11-30.
- It is the top of at least 35 variants scored on that half.
- On PRMB it is below SynCal + change point alone: -0.25 [-0.45, -0.05] on dev and -0.12 [-0.32, +0.09] on test. It
  also flags more PRMB steps than SynCal: 5,927 vs 5,718 on test.

The Step 534 candidate (corrected global score only) passes Omri's one-sided bar on test: +1.49 [-0.13, +3.18], with
3.55% of draws at or below 0. Its gain exists only at SynCal's borrowed opening count. At its own synthetic
calibration it gives +0.13 [-1.55, +1.85] on dev and opens 1,266 answers.

## Files

| file | what |
|---|---|
| `versions.py` | Re-scores 5 arms x 4 cells from the frozen Step 534 predictions with `stage2.Side`. Asserts parity with every metric and delta in `RESULT_DEV/TEST.json`. Adds two descriptive contrasts against SynCal: the combination, and the plain-mean control. |
| `VERSIONS.json` | Its output: per-arm metrics (PB: exact, clean, opened, step-0 first flags, per-subset F1; PRMB: kept-correct and passed-error rates, flag rate) and paired question-group bootstrap contrasts (2,000 draws, seed 20261118). |
| `plot_versions.py` | Draws `figures/fig1..fig4`. Fig. 1 and 2 are the email's published-context charts with the new version added. Fig. 3 is the PRMB TPR/FPR iso-PRMScore chart. Fig. 4 is a forest plot of each change minus SynCal. |
| `REVIEW_HE.html` | The Hebrew review page, also published as a private Artifact. |
| `advisor_review/` | The reviewer agent's scripts, logs and JSON, plus its report (`ADVISOR_REPORT.md`, saved verbatim). |
| `scratchpad_archive/` | The red-team code from this session's scratchpad (`redteam_A/B/C`). It includes `redteam_C/rt_common.py`, which the frozen code of Steps 535 and 537 imports from the scratchpad path. |
| `ARCHIVE_SHA256.txt` | The sha256 of every file in `advisor_review/` and `scratchpad_archive/` at archive time. |

Run from the repository root:

```bash
.venv/bin/python -B results/syncal_day_review_2026-12-02/versions.py
```

```bash
.venv/bin/python -B results/syncal_day_review_2026-12-02/plot_versions.py
```

## Rerunning code that points at the session scratchpad

The frozen code of Steps 535 and 537, the red-team scripts and the reviewer's scripts all use this absolute path:

```
/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad
```

A reboot clears it. To rerun them unchanged, copy the archived folders back to it:

```bash
S=/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad; mkdir -p "$S" && cp -R results/syncal_day_review_2026-12-02/scratchpad_archive/redteam_A results/syncal_day_review_2026-12-02/scratchpad_archive/redteam_B results/syncal_day_review_2026-12-02/scratchpad_archive/redteam_C results/syncal_day_review_2026-12-02/advisor_review "$S"/
```

Restoring the helper alone is enough for Steps 535 and 537. The archived `rt_common.py` has sha256 `bf109acb499606eba1370d394af29db36a9171663bf8d07c7882db081ed04b63`. That is the hash recorded in Step 537's `FREEZE.json` and in Step 535's `factorial/FACTORIAL_RESULT.json`.

Not archived: the reviewer's regenerated npz files (`stage0_rerun/*.npz`, `b1_rerun/*.npz`, about 20 MB). Its scripts
rebuild them.

## Dependencies outside git (not committed here)

The Step 534-537 code also loads code or data from folders that have no tracked files. They were made in other
sessions, so committing them waits for Omri:

- `results/ssl_feature_diagnostics_v1_2026-11-26`: replay npz, label metadata and `SPLIT.json`;
- `results/ssl_position_recalibration_dev_v1_2026-12-01`: modules loaded by Step 534's `run.py`;
- `results/ssl_pb_change_point_fallback_holdout_2026-11-30`;
- `results/ssl_pb_change_point_anchor_dev_v1_2026-11-30`: the change-point code;
- `results/ssl_synthetic_readout_dev_v1_2026-11-27`: `phase1.py`;
- `results/ssl_drop_energy_js_dev_v1_2026-11-26`: used by Step 535's clean-host code;
- `results/ssl_direction_flip_dev_v1_2026-11-26`: `run.py` (added 2026-12-03);
- `results/ssl_position_correction_fixed_gate_dev_v1_2026-11-30`: `run.py` (added 2026-12-03);
- `results/ssl_pb_ema_first_crossing_dev_v1_2026-11-28`: `FREEZE.json` (added 2026-12-03);
- `results/pb_f1_search_v1`: Step 530, the change point's frozen description (cited; the trace shows no open);
- `local_cache/rz_bundle_a424b15d`: the gitignored telemetry bundle.

**Corrected 2026-12-03.** The first version of this list gave six folders and a seventh for Step 530. The page and
HISTORY Step 538 also say seven. Step 534's Stage-0 open-file trace (`advisor_review/trace_stage0_534.json`) shows
more:
- Nine folders with no tracked file were opened, plus the bundle. The three marked "added 2026-12-03" were missing.
- Untracked npz files inside tracked folders were opened too:
  - `claude_review_codex_integration_2026-12-01/*_arm_scores.npz`;
  - `ssl_step_threshold_v1/dev_rule_agentS2/out/RULES_*.npz` and `ssl_step_threshold_v1/out/*PHASE1_TEST_FLAGS.npz`;
  - Step 534's own `FROZEN_*.npz`, since `results/**/*.npz` is gitignored.

The candidate frozen on 2026-12-03 (`results/syncal_cgcp_frozen_v1_2026-12-03`) needs none of this code. It needs two
hashed input files from `ssl_feature_diagnostics_v1_2026-11-26`.

## Audit summary

The reviewer's report is in `advisor_review/ADVISOR_REPORT.md`. Claude checked the cited numbers against the files
named there.

| claim | verdict |
|---|---|
| The numbers are right | Holds. About 75 numbers from Steps 534, 536 and 537 reproduce exactly, and so does every value in `VERSIONS.json`. |
| Protocols came before results | Mostly. Step 534 tagged its protocol at 09:39:20, before any labelled number. But `run.py` is missing from its Stage-0 commit, and its freeze and dev scoring share one commit. Step 535's clean-host protocol was committed together with its results. Step 537's binding version changed the step-0 rule after Step 535 (disclosed). |
| The freeze read no labels | Holds. A live trace covered Step 534 Stage 0 and Step 537 B1. Step 536 reads dev labels for two gates, as its protocol says. |
| Step 534's test half is an independent check | No. Test labels were read by at least 16 computations on 11 occasions since 2026-11-19, and this review adds more. Later choices depended on those looks. |
| The +2.24 dev gain is a fair estimate | Inflated by selection. It is the best of 6 head swaps (the runner-up is +1.98) after more than 100 PB-dev configurations; the winner's curse is about +0.18 to +0.64. |
| The gain does not depend on the operating point | No. At its own calibration the gain is +0.13 [-1.55, +1.85]. With each score at its best threshold the gain is +1.65. |
| The position correction causes the PB gain | Not supported. Placebos do nearly as well, but the CIs (about +/-1.7) do not show the opposite either. |
| The gain splits into step 0 and answer choice | Dev only: +1.10 / +1.14 on dev, +0.65 / +0.84 on test, both CIs including 0. |
| No PRMB loss | Against SynCal, yes. Against SynCal + change point, a small loss: -0.25 dev, -0.12 test. Flagged step counts are not matched. |
| gsm8k carries the gain | Noise: its share has a bootstrap range of [-0.66, 2.34], and the heterogeneity test is null. |
| Step 536's secondary lead (+1.97) | Does not hold: -1.35 cross-fitted, and 45.74 vs 45.87 for the current recipe on the same answers. |
| The recipes rebuild from git | Not yet. See the two sections above. |

# Confirmation test of SynCal-corrected-global-cp-v1: DRAFT, not approved

**Status.** This is a proposal. Nothing in it runs until Omri approves it and chooses the data. Writing it ran nothing
and read no labels.

**Question.** On data that nobody in the project has seen, does the frozen candidate find first errors better than
frozen SynCal?

## What is tested

- **One arm.** `SynCal-corrected-global-cp-v1` exactly as frozen (`RECIPE.md`). The drift check must print "No
  drift" before the predictions are written and again before the scores are computed.
- **One comparator.** Frozen SynCal: the `syncal_frozen` output of the same `recipe.apply` call.
- **Descriptive rows, declared now, with no claim attached:**
  - SynCal + change point: the same change-point rule on SynCal's own score. It shows what the corrected score adds
    beyond the change point.
  - The corrected score without the change point.
  - The corrected score at its own calibration: GAP candidates whose corrected score is above Step 534's frozen
    recalibrated threshold.
    - The threshold is 1.10483 for the ProcessBench format and 1.80920 for the PRMBench format, from Step 534's
      `FREEZE.json`.
    - This row shows whether the gain needs SynCal's count.

## Data (Omri's choice)

**Requirements:**
- **Unseen.** No one in the project has read the data's labels. The ProcessBench and PRMBench halves used so far are
  excluded.
- **Same model and code.** Telemetry comes from the same 7B scoring model and the same STEPS extraction code (hashes
  recorded), in one teacher-forced pass, with no labels needed.
- **Labels and groups.** First-error step labels (ProcessBench format) or step labels (PRMBench format), plus a
  question id for grouping the bootstrap.
- **Size.** Large enough for the test to have a chance (see the power section).

**Candidates named in project notes.** None was checked for this recipe:
- **MR-GSM8K.** CLAUDE.md names it as the first external candidate after a method is locked. Its overlap with GSM8K
  sources must be audited first. It needs new telemetry, which is new inference and needs Omri's approval.
- **Hard2Verify and Socratic-PRMBench.** Their labels were read for other methods (C4.U, Step 518). So they are not
  untouched for the project, although this recipe was not tuned on them. Whether STEPS-format telemetry from the same
  scoring model exists for them is not checked.
- **The self-generated answers (890 labelled, Step 463).** Their labels were read in Step 463. They are also a
  different regime: the model's own answers, not teacher-forced text written by others.

**Which parameters.** ProcessBench-format data use `PARAMS_processbench.npz`, and PRMBench-format data use
`PARAMS_prmbench.npz`. With ProcessBench-format data only, the PRMBench evidence stays development evidence.

## Endpoints and decision rule

**Primary, ProcessBench format.**
- **Endpoint.** Official F1 of the candidate minus official F1 of frozen SynCal.
- **Bootstrap.** A paired bootstrap over question groups (2,000 draws, seed 20261118).
- **Pass (Omri's bar).** Fewer than 5% of draws have the difference <= 0.
- **Also reported, no decision.** The point estimate and the two-sided 95% CI.

**Secondary, PRMBench format, only if such data are included.**
- **Endpoint.** PRMScore of the candidate minus PRMScore of frozen SynCal.
- **Non-inferiority margin.** -0.50, as in Step 534.
- **Pass.** Fewer than 5% of draws have the difference <= -0.50.
- **Reported beside it.** The flagged-step counts of all rows.
  - The candidate flags more steps than SynCal by construction, because the change point adds steps.
  - No threshold is moved to equalize the counts, since that would be a new variant.

**Outcomes:**
- **Pass:** the candidate beat SynCal on untouched data, for this model and this data.
- **Fail:** the candidate stays a development candidate, and the result is written as a negative result
  (`/negative-result`). Nothing is re-tuned on that data.

## Power (approximate)

The estimate assumes a normal approximation, with the standard error read from the bootstrap CIs on the two
ProcessBench halves (about 1.0 F1 at about 1,700 answers) and scaled by 1/sqrt(N).
- **What a pass needs.** At about 1,700 answers, the observed gain must exceed about +1.6.
- **The true gain is probably smaller than observed.** The candidate is the top of at least 35 variants on the test
  half, so its true gain is likely below the observed +2.2.

| true gain | about 1,700 answers | about 3,400 answers | about 5,100 answers |
|---|---|---|---|
| +1.0 F1 | 26% | 41% | 53% |
| +1.5 F1 | 44% | 68% | 83% |
| +2.2 F1 | 71% | 93% | 98% |

For 80% power, a true gain of +1.5 needs about 4,700 answers, and +2.2 needs about 2,200.

## Placebos, declared in advance (optional; they need separate approval)

These are mechanism diagnostics. They do not change the pass decision. They copy the red team's test placebos:
- **P1, zero table:** the trio's answer-z without position centering.
- **P2, shuffled table:** the position table with its positions shuffled, by one permutation fixed now with seed
  20261203.
- **P3, noise:** the trio replaced by Gaussian noise, with seed 20261203.

Each placebo needs its own L-SML fit and its own frozen parameters on the old dev half, without labels, before the new
data are opened. That is new work, so it is not part of this freeze.

## Order of operations

1. Omri approves this protocol and names the data. The approved version is committed and tagged before anything runs.
2. Telemetry for the new data is produced without labels. The code and output hashes are recorded.
3. The drift check runs on the frozen candidate.
4. The recipe runs without labels, giving the candidate, SynCal and the descriptive rows. The predictions are written,
   hashed, committed and tagged. Only after that are the labels opened.
5. One scoring run reads the labels and computes every declared endpoint and row.
6. Everything is reported, whatever the outcome, together with the selection history:
   - the arm is the top of at least 35 variants on the old ProcessBench test half;
   - those halves were read at least 16 times on 11 occasions;
   - the change point joined the candidate before any untouched test.

## Ledger of looks

- `LOOKS.md` in the confirmation folder records every computation that opens the new labels: date, script, its
  sha256, and what it computed.
- The planned number of looks is one. Any further look is listed there, and the report says how many there were.
- A bug found after the look is fixed in a new commit. The first run's output stays, and both outputs are reported.

## Decisions for Omri

1. Which data, and whether PRMBench-format data are included.
2. Whether the decision rule is the one-sided share < 5% (as proposed), and whether a minimum gain of interest should
   be added.
3. The PRMBench non-inferiority margin (proposed: -0.50, as in Step 534).
4. Whether to freeze the placebos (P1 to P3) before the data are opened.
5. Whether new telemetry (inference) is approved, if the chosen data need it.

## Note added 2026-12-03: a second frozen candidate

Omri froze an alternative candidate the same day, `SynCal-corrected-simple-v1`
(`results/syncal_simple_frozen_v1_2026-12-03/`, HISTORY Step 540). It uses one position-corrected score and one
threshold calibrated on synthetic pairs, with no borrowed count and no change point. This protocol was written for one
candidate. Before any untouched data are opened, one more decision is needed:

6. Which candidate is primary, with the other reported as secondary, or which multiplicity correction applies if both
   are primary (for example Holm over the two ProcessBench comparisons). The choice is declared in the approved,
   tagged version of this protocol, before step 2 of the order of operations.

The text above this note is unchanged.

## Omri's decision, 2026-12-03 (answers decision 6)

`SynCal-corrected-simple-v1` is the primary candidate, framed as one global score and one synthetic threshold
(HISTORY Step 542). `SynCal-corrected-global-cp-v1` is secondary: reported, with no claim. The rest of this draft was
written for CGCP and still needs revising for the primary candidate before Omri approves it.

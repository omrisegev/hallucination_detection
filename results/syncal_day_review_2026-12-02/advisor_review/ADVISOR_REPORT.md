# Rigor review of the 2026-12-01/02 SynCal experiments: reviewer report

This is the final message of an independent reviewer agent (Fable model), run by Claude on 2026-12-02 because
`/advisor` is not an available command. The agent was not allowed to write files, so Claude saved its
message here verbatim (indentation removed). Its scripts, logs and JSON outputs are in this folder; the
paths inside them still point to the session scratchpad (see ../README.md for how to rerun).

The message is model output. Claude checked these numbers against the files before using them:
recal_check.log (own-calibration +0.13), extra_checks.json (operating point, winners curse),
mechanism_q6.json (split, strata, subsets), and RESULT_DEV/TEST.json of Step 534 (+1.43, -0.25).
The counts of test-side looks (>=16 computations, 11 occasions) and of variants (>=35) are the agent's
own tally from git and logs; no file in this folder records them.

---

I wasn't allowed to write REPORT.md: the harness blocks report files from subagents, so this message is the report. My scripts and their .log/.json outputs are in /private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review/. The repo's tracked status is unchanged.

**Verdict: every number I checked reproduces exactly, but the two headline conclusions are wrong. "Confirmed" and "best PB version still competitive on PRMBench" fail the pre-declared rules, and the PB gain exists only at SynCal's borrowed opening count, on a test half used many times before.**

**Q1. Pre-registration and hashes: mostly OK, with concerns.**
- **Step 534:** the protocol was tagged at 09:39:20, before any labelled number for a new arm. Every hash matches, and re-running predict() regenerates all four frozen npz files identically.
  - run.py is missing from the Stage-0 commit.
  - The freeze and the dev scoring share one commit, so their order rests on file times only.
  - The test predictions were sealed by a committed hash before the test look.
- **Step 535:** the clean-host protocol was committed only together with its results.
- **Step 536:** the order is OK.
- **Step 537:** the real pre-registration is the B1 revision, which changed the step-0 rule after Step 535 (this is disclosed).
- **Rebuilds:** the frozen arms depend on untracked modules and on a file in a session scratchpad (/private/tmp/.../redteam_C/rt_common.py). A clean checkout cannot rebuild them.

**Q2. Test-side looks: problem.** At least 16 computations on 11 occasions since 11-19 read test labels; the red team alone ran more than 30 test variants. Later choices depended on those looks:
- the change point entered Step 534 because of its test results;
- the agendas of Steps 535 and 537 came from the red team's test placebos;
- "confirmed" was declared after the test look.

**Q3. Label isolation.**
- **Step 534 Stage 0: OK.** A live trace of files opened and arrays read shows no label read.
- **Step 537 Stage B1: OK.** All 81 frozen arrays come out identical, with no label read. The stability refits I checked only by reading the code.
- **Step 536 Stage A: not label-free.** It reads dev labels for gates 5 and 7, as its protocol says. The question's premise is wrong, not the protocol.

**Q4. Selection on dev: problem.**
- More than 100 PB-dev configurations were tried in this line.
- The candidate was the best of 6 head swaps: +2.24, with the runner-up at +1.98.
- The operating point was switched to SynCal's count after the corrected score's own calibration showed no gain. At that calibration it scores +0.13 [-1.55, +1.85], opening 1,266 answers.
- The drop from +2.24 to +1.49 fits selection inflation. Three things explain it:
  - picking the best of the 6 swaps adds an estimated +0.18 to +0.64;
  - on dev, SynCal's count sits 0.05 F1 below the corrected score's best threshold but 0.64 below the original's, so best threshold to best threshold the gain is +1.65;
  - the drop is about 0.6 SD of plain noise.

**Q5. The focus candidate (corrected global + change point): problem as worded.**
- Its PB test gain over SynCal excludes 0.
- It was declared a descriptive arm in both PROTOCOL.md and Omri's decision note.
- Its change point was chosen partly on this test half.
- "Best" is the top of at least 35 variants scored on that half.
- On PRMBench it is below SynCal + change point (dev -0.25 [-0.45, -0.05], test -0.12) and flags more steps than SynCal (5,927 vs 5,718 on test).
- Its PB lead over SynCal + change point is uncertain: +1.43 [-0.31, +3.23].
- **What can be claimed:** the highest PB F1 of the Step 534 arms on a reused half, with PRMBench equal to SynCal. Descriptive and unconfirmed.

**Q6. Mechanism: concern.**
- **The split reproduces on dev only.** Step 535 splits the gain into which answers get opened and where the first flag lands. That split holds on dev in both orders (+1.10 / +1.14), but on test it is +0.65 / +0.84 with both CIs including 0.
- **The step-0 fix alone falls short.** Step 537's pre-registered step-0 rule recovers only +0.36 to +0.46, and the new candidate stays below the Step 534 recipe by -1.78 [-3.25, -0.32]. Only replacing the three surprise channels with noise matches that recipe on PB, and it costs about 0.8 on PRMBench.
- **"Not the position table" is absence of evidence.** The tested CIs span about +/-1.7.
- **Length is a minor factor.** About 80% of the answer-level discrimination gain survives within subset x length strata, on both halves.
- **Subset dominance is not supported.** The heterogeneity test is null on both sides. gsm8k's 57% share of the test gain has a 95% bootstrap range of [-0.66, 2.34].
- **The weight shift is not sufficient.** It is already present in the consensus head, which on its own scores -0.46.

**Q7. Overclaims.** About 75 numbers from Steps 534, 536 and 537 reproduce exactly, so no number is wrong. The overclaims are wording:
- "confirmed": the pre-declared verdict was "promising, unconfirmed".
- "froze every arm before any label was read": true of the code, but the arm was chosen with dev labels and the change point with test labels.
- "gsm8k carries 57% of the gain": noise.
- Step 535's causal title.
- Step 536's "secondary lead" (+1.97): it reverses to -1.35 when cross-fitted, and it is below the current recipe on the same answers (45.74 vs 45.87).

**Q8. Advisor view.**
- **I would require:**
  - untouched data, with one arm, endpoint, margin and decision rule declared before looking;
  - placebos declared in advance on that data;
  - an operating point not borrowed from SynCal;
  - a count of everything tried;
  - a PRMBench comparison against its best arm at matched step counts;
  - frozen recipes that rebuild from git.
- **Both verdicts:** under the strict rule (CI lower bound above 0), the corrected global score fails on the reused half (-0.13). Under Omri's rule it passes (3.55% of draws at or below 0). The change-point version passes both but is not an independent test.
- **Honest wording now:** "At SynCal's opening count, the corrected global score raised PB F1 by +2.24 on dev and +1.49 [-0.13, +3.18] on a previously used test half, with no PRMBench loss. At its own calibration the gain disappears, and placebos of the same channels do nearly as well. Development evidence, unconfirmed."

**Recomputed table** (2,000-draw question-group bootstrap; PB is F1, PRMBench is PRMScore):

| arm | PB dev | PB test | PRMB dev | PRMB test |
|---|---|---|---|---|
| SynCal (frozen) | 43.64 [40.58, 46.49] | 43.34 [40.21, 45.87] | 68.91 [68.01, 69.90] | 68.56 [67.61, 69.46] |
| corrected global | 45.87 [42.78, 48.84] | 44.83 [41.55, 47.42] | 68.66 [67.75, 69.64] | 68.45 [67.53, 69.34] |
| corrected global + change point | 47.14 [43.92, 49.99] | 45.56 [42.36, 48.24] | 68.92 [68.04, 69.89] | 68.57 [67.64, 69.44] |
| SynCal + change point | 44.40 [41.31, 47.16] | 44.13 [41.05, 46.79] | 69.17 [68.27, 70.12] | 68.68 [67.75, 69.56] |
| (cg + cp) minus SynCal (share of draws <= 0) | +3.51 [+1.55, +5.49] (0.0005) | +2.22 [+0.33, +4.21] (0.0130) | +0.01 [-0.23, +0.24] (0.4785) | +0.01 [-0.22, +0.23] (0.4795) |

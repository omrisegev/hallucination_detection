# Writing plan

Draft 1, 2026-12-04. It goes with `OUTLINE.md` (the chapters) and `SOURCE_MAP.md` (the files behind every number).
- **No deadline is set** (Omri, 2026-12-03), so the order below follows what each chapter depends on.
- **Omri's order:** the literature survey and the theory first, because they will not change. Results, conclusions and
  extensions wait.
- **The advisors** see the outline first, then one chapter, then the whole thesis.

## Stage 0: settle the outline (Omri)

Before any chapter is written:
1. Approve or change the outline, including its two refinements: related work as its own chapter, and one experiments
   chapter.
2. Decide the points that block writing:
   - the exact registered title, and whether it may change;
   - the names on the supervisors page;
   - for Chapter 4, one release and one method of record;
   - where the "alternatives that did not help" section goes (6.11).
3. Send the outline to the advisors. This needs your explicit yes, and I can draft the email.

## Stage 1: the papers (before Chapters 2 and 3)

The lists come from the related-work and theory notes of 2026-12-04; `SOURCE_MAP.md` (Chapter 2) gives each paper's
status.
1. **Get the missing PDFs.** You provide them, or approve each download.
   - Benchmarks: PRMBench (the primary benchmark; confirm its authors and the PRMScore weights), Hard2Verify,
     Socratic-PRMBench.
   - Step labels behind PRMs: PRM800K ("Let's verify step by step"), Math-Shepherd.
   - Theory: the spectral meta-learner (Parisi et al., PNAS 2014), Dawid and Skene (1979).
   - Answer-level uncertainty: the original semantic entropy paper. The repository's digest under that name is a
     different paper.
   - Calibration: conformal risk control, Learn-then-Test.
   - Change detection: Bayesian online change-point detection, and a standard CUSUM reference.
2. **Extract and digest the PDFs already in `papers/`** with `/paper-digest`, which updates `papers/index.md`:
   - PRISM (`papers/2606.09078v1.pdf`), R-PRM, CARE and the Ising model over judges;
   - ARES, SLIDER and BR2-PRM, whose PDFs were matched by title only, so check them first.
3. **Re-digest the thin or wrong digests:** EPR, inference-time conformal reasoning, Semantic Entropy Probes, FUSE, the
   Qwen PRM lessons paper, Spilled Energy, the area under the entropy curve, Semantic Energy, Jaffe 2015 and L-SML 2016.
4. **Fix the digest errors** found on 2026-12-04:
   - **EPR.** The digest calls three precision-recall AUCs ROC-AUCs, treats the judge's agreement with humans as a
     result, names a model that was not evaluated, and omits that WEPR is supervised. `papers/index.md` repeats the
     ROC-AUC claim.
   - **Inference-time conformal reasoning.** The digest's numbers are not in the extract.
   - **Semantic Entropy Probes.** The digest gives a venue (ICML 2024) that the extract does not support.
   - **uPRM.** "About 5.5 GPU-hours" should be about 5.5 hours on 8 GPUs, roughly 44 GPU-hours.
   - **Jaffe 2015.** The digest lists DS-EM and averaging as comparators. The paper compares majority vote, SML, i-SML
     and an oracle ML rule.
   - **Shaham et al.** The digest writes "Spectral Meta-Learner (L-SML)", which mixes up two methods.
5. **Check venues and versions.**
   - Venues: CROP, EPR, ProcessBench, the Qwen lessons paper, R-PRM, ARES, BR2-PRM, CARE, Hard2Verify, PRM800K.
   - The repository's full texts are arXiv versions, so check lemma and equation numbers against the published papers.
6. **Do not edit code or frozen results to fix wording.** Record the corrections in the thesis text instead.
   - `spectral_utils/fusion_utils.py` (`sml_fuse` docstring, "Paper 1" / "Paper 2"): the frozen recipes' drift checks
     hash this file.
   - `spectral_utils/glossary.py` calls PRMScore a macro over eight error types. The code pools all non-control steps,
     and there are nine classes.
   - The PRMBench table header in `results/ssl_step_threshold_v1/RESULT.md` mislabels a false-flag rate.

## Stage 2: Chapter 2 (related work), then Chapter 3 (background)

- **Chapter 2 first.** It fixes the list of competing methods and their access, which Chapter 7 reuses (Table 2.1).
- **Chapter 3** comes from the extracted full texts. Our own derivations (3.7) are marked as ours.
- **The first chapter for the advisors** is your choice. I suggest Chapter 2: it is the first in order, and an error
  there is cheap to fix early. Chapter 3 is the alternative, because it frames what we adapted from the advisors' own
  line of work.

## Stage 3: Chapter 6 (method), then Chapter 5 (problem formulation)

- **Chapter 6.** The text follows the frozen recipe. Table 6.3 (the ablation) and Figures 6.2-6.4 come from scripts
  that read the files in `SOURCE_MAP.md`.
- **Chapter 5** is short. It needs the PRMBench paper for the official PRMScore definition.

## Stage 4: Chapter 4 (preliminary study), then Chapter 1 (introduction)

- **Chapter 4** is written once the release and the method of record are chosen.
- **Chapter 1** is written last among the first six, because it summarizes them. Its contribution list waits for the
  confirmation test.

## Stage 5 (waits): the confirmation test, then Chapters 7-9 and the abstracts

1. **Revise the confirmation protocol for the primary rule.** The draft
   (`results/syncal_cgcp_frozen_v1_2026-12-03/CONFIRMATION_PROTOCOL_DRAFT.md`) was written for the secondary candidate.
2. **Omri approves the protocol and chooses the untouched data.** By the draft's power estimate, about 1,700 answers
   detect a true +1.5 F1 with probability 44%, and 80% needs about 4,700.
3. **Run the test once,** then write Chapter 7.
4. **Then Chapter 8** (the PRM extension), **Chapter 9** (conclusions), and the English and Hebrew abstracts.

## How the text gets into Overleaf

- **Overleaf holds the `.tex` files.** You upload files there. I do not upload or push anything without your yes.
- **This repository holds the scripts** (proposed folder: `docs/thesis/scripts/`).
  - One script writes `numbers.tex`, with one LaTeX macro per number (for example `\PBdevFOne`). Each macro carries its
    file and key in a comment.
  - Other scripts write the figures as PDF.
  - The scripts read only the files listed in `SOURCE_MAP.md`.
- **After you approve the outline,** I can prepare a LaTeX skeleton as a zip to upload. It would hold the front matter
  as in the reference, empty chapters with their headings, a `numbers.tex` stub and a bibliography file.

## Rules for every stage

- **Numbers.** No number is typed by hand. Each one comes from a saved file through `numbers.tex`.
- **Names.** No internal version or arm names appear in the text.
- **Evidence.** Development results are called development results, and the number of variants tried is stated.
- **Borrowed ideas** are cited as adaptations.
- **Panels.** Methods with different access go in separate panels.
- **Labels.** A figure script that reads labels needs your OK: Fig. 1.1, and the independence measurement for Box 3.1.
- **Frozen files.** Nothing frozen is changed, including the code files the drift checks hash.

## Open decisions for Omri

1. The outline and its two refinements.
2. The exact title, and the names on the supervisors page.
3. The release and method of record for Chapter 4.
4. How Chapter 1 presents the two benchmarks. The method's development gain is on ProcessBench (+3.26), while PRMBench
   is the primary benchmark (+0.12, not significant).
5. Where 6.11 goes.
6. Runs you have not approved, which are needed only if you want them in the thesis:
   - L-SML against the plain mean, under the method's own threshold;
   - the global score without the dominant-frequency channel;
   - the step readout under the current scoring model;
   - per-answer against dataset-level fitting, under the current contract;
   - the independence measurement for the method's 16 channels (Box 3.1);
   - the native PRM scored on the same halves, which would give the first truly matched supervised row (Chapter 7).
7. Downloading the missing papers (Stage 1).
8. The confirmation protocol and the choice of untouched data (Stage 5).
9. Which chapter goes to the advisors first.

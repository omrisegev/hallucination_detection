# Prompt for the agent that starts the thesis writing (2026-12-03)

Paste everything below the line into the next session (Claude Code, this repository, on the Mac).

---

You are starting a new phase of this project: **writing Omri's master's thesis**. Experiments stop here
unless Omri asks for one. In this first session you **plan the thesis with Omri**; you do not write
chapters yet. The session ends with an outline that Omri has approved, a source map and a writing plan,
all committed.

Talk to Omri in Hebrew. The thesis itself is in English (Idan's reference thesis has an English body and a
Hebrew abstract at the back); confirm that with Omri.

## 0. Orientation (do this first)

1. Run the session-start orientation from `CLAUDE.md` ("Session start"): fetch, list branches and
   worktrees, say which line you think is live, and wait for Omri to confirm.
2. Read `docs/AGENT_OPERATING_CONTRACT.md`, the "Standing rules" table at the top of `LESSONS.md`, and
   the top of `PROGRESS.md`.
3. Read this file to the end before you open any other source.

## 1. The reference thesis: what "a thesis for Ofir" looks like

Omri gave a reference: **Idan Cohen, "Deep Local Conformal Autoencoders for Semi-Supervised Acoustic
Scene Mapping and Speaker Tracking"**, M.Sc. thesis, Bar-Ilan University, 2024. Its supervisors were
Prof. Sharon Gannot and Dr. Ofir Lindenbaum. Ofir is one of Omri's advisors too, with Bracha
Laufer-Goldshtein (and Amir Averbuch on some threads; see `docs/meetings/`).
- **PDF:** `/Users/osegev/Downloads/Thesis__Idan___example (1).pdf` (58 pages, LaTeX/LuaTeX). It is
  someone else's work: do not copy text from it and do not commit it. Use it for structure, length and
  tone only.
- **Reading it:** the Read tool cannot render this PDF here (no poppler). This works:
  `python3 -E -P -c "import fitz,sys; d=fitz.open(sys.argv[1]); print('\n'.join(p.get_text() for p in d))" "<pdf path>"`
  (PyMuPDF is in the user site of `/Library/Frameworks/.../python3`; `-I` hides it).

**Its structure** (page numbers are the body's own numbering):

| part | content | pages |
|---|---|---|
| Front matter | Title page; a page naming the supervisors; acknowledgements; contents; list of figures (14); list of tables (2); list of abbreviations (~35); list of publications (one ICASSP 2024 paper) | ~10 unnumbered |
| Abstract | One page: the application motivation, the gap in classical methods, the idea, Part I in one paragraph, Part II in one paragraph | i |
| 1. Introduction | 1.1 Research motivation; 1.2 Goals and existing solutions, with one subsection per task. The related work lives here, as a survey grouped by approach (classical, probabilistic/Bayesian, supervised deep, semi/weakly supervised), ending at the gap the thesis fills | 1-3 |
| Part I (first task) | 2. Background: problem statement, features, the base method (LOCA); 3. Proposed algorithm: data collection, training, inference; 4. Experimental study: simulated setting, comparisons, extrapolation | 4-18 |
| Part II (second task) | 5. Problem formulation; 6. Proposed approach: the modified method, the training paradigm, parameters; 7. Experimental study: measures, four simulations (method comparison with named competing methods, number of labelled anchors, generalization, multi-scenario), ablation | 19-36 |
| 8. Conclusions | 8.1 Summary (one paragraph per part); 8.2 Future directions, as named paragraphs | 37-38 |
| References | 66 entries, numbered | 39-44 |
| Hebrew | Hebrew abstract (a translation of the English one), the supervisors page and title page in Hebrew, at the back | א-ג |

What to take from it:
- **About 38 body pages**, not a 200-page record. Each experimental chapter answers a stated question
  with a figure or table, and names its competing methods and measures before the results.
- **Two parts, each built like a paper** (problem, method, experiments). Part I matches his published
  paper. The introduction and the conclusions tie the parts together.
- **Tone:** first person plural, plain sentences, the intuition before the equation, every symbol
  defined at first use, one figure illustrating the method before its math.
- **The modifications are the contribution.** He states plainly what he changed in the base method
  (an anchoring loss, single-step minimization, the synthetic-aperture paradigm) and shows each in an
  ablation. Our equivalent is what we changed in the spectral-fusion lineage (Parisi/Jaffe-Nadler L-SML)
  and why.

## 2. The hard part: hundreds of steps into one story

This project has more than 600 HISTORY steps (some numbers repeat), many lines, several frozen candidates and
many negative results. The thesis cannot follow that chronology. Your main job in this session is to
propose **which lines go in, as which part, and what is left out**, and to get Omri's decision.

**Do not decide the story yourself.** Propose two or three outlines, each a list of chapters with the
evidence behind every chapter and its status, and ask Omri to choose. Candidate building blocks to check
(verify each against its files; this list is a starting point, not a decision):
- the problem: label-free, gray-box, single-pass detection and **step-level localization** of reasoning
  errors from the generating or scoring model's own token telemetry (entropy, log-probabilities);
- the spectral fusion lineage the project builds on (SML, L-SML, Jaffe-Nadler), and the reasons it
  needed changes for this problem (`papers/digests/`, `docs/JOINT_LSML_METHOD_CARD_2026-09-17.md`);
- final-answer detection on the historical cells (the early Nadler/L-SML results; `Experiments_Report.md`);
- step-level localization on ProcessBench and PRMBench: the per-answer flag count (GAP), and the
  dataset-level self-supervised threshold (SynCal), up to the frozen candidate
  `SynCal-corrected-global-cp-v1` (Steps 530-539);
- the frozen recipes C4.U and CT7 (sections at the top of `CLAUDE.md`);
- the negative results that shaped the method (they can be a short "what did not work" section with
  pointers, or an ablation, not a chapter each).

Omri's standing preferences that constrain the story (memory and `CLAUDE.md`): PRMBench is primary and
ProcessBench is the external evaluation; label-free methods with no hand-picked prior knowledge; no
fixed-weight averaging presented as a method; telemetry-only methods are preferred when they work; one
PRM per benchmark cell; no Best-of-N framing (FUSE already published label-free ensembling, and the
thesis must state how it differs from FUSE).

## 3. Rules for every claim in the thesis

- **Every number comes from a saved file**, formatted by a script, with the file named in the source
  map. Never retype a number from a summary, a HISTORY entry or this prompt (`LESSONS.md`, 2026-12-03).
- **Development evidence is not confirmation.** Both halves of both benchmarks were read many times.
  The confirmation protocol (`results/syncal_cgcp_frozen_v1_2026-12-03/CONFIRMATION_PROTOCOL_DRAFT.md`)
  waits for Omri's approval and his choice of untouched data. Until a confirmation runs, the thesis says
  "development results" and reports how many variants were tried. Ask Omri whether the confirmation
  test should run before the results chapter is written.
- **No internal version names** in thesis text (AUTO, CHAIN, TELE16, Rule C, arm letters). Describe the
  method instead. A table of internal ids can sit in an appendix if Omri wants traceability.
- **Fidelity to cited work.** Describe a borrowed idea as an adaptation and cite it; do not claim the
  author's method (CLAUDE.md, "Borrowing from a paper").
- **Separate panels** for different targets or access levels (final-answer vs step-level; label-free vs
  calibrated vs supervised comparators); state each method's access.

## 4. Where the material is

| source | what it holds |
|---|---|
| `CLAUDE.md` | Omri's decisions by date, the frozen recipes, scope changes |
| `PROGRESS.md` | current state, open decisions |
| `HISTORY.md` | the step log; Steps 530-533 are only in this Mac's working tree, uncommitted (other sessions' text) |
| `Research_Directions.md` | the roadmap and aggregated results by direction |
| `Experiments_Report.md` | the earlier advisor-facing summary (final-answer line) |
| `RESEARCH_EVIDENCE_LEDGER.md`, `GLOSSARY.md` | claims with sources; definitions |
| `docs/meetings/` | advisor emails and decks, including `Advisor_Feedback_May2026.md`, `RESEARCH_PROPOSAL_JUNE2026.md`, `advisor_prep_2026-11/EMAIL_DRAFT_v2.md` and its figures |
| `results/ssl_step_threshold_v1/email_2026-11-22/EMAIL_DRAFT_v2.md` | the plainest current description of SynCal |
| `results/syncal_day_review_2026-12-02/README.md`, `results/syncal_cgcp_frozen_v1_2026-12-03/RECIPE.md` | the latest line's audit and its frozen spec |
| `papers/index.md`, `papers/digests/` (75 digests) | the literature, already digested; start the related-work map here |

Use sub-agents for reading across many files (CLAUDE.md, "Sub-agent patterns"), and synthesize their
findings yourself.

## 5. Questions to settle with Omri in this session

Ask these with the question tool, a few at a time, not as one long list:
1. Institution, degree and template: Tel Aviv University? A required LaTeX class or format, a page
   limit, a Hebrew title page and abstract?
2. Deadline, and when the advisors should see a first draft (outline, then one chapter, then all?).
3. Which outline (section 2), and what goes to an appendix.
4. Is there a paper, or a planned one, that one part should match (as Idan's Part I matched his ICASSP
   paper)?
5. Whether the confirmation test runs before the results chapters are written.
6. Where the text lives: LaTeX in this repository (proposal: `docs/thesis/`), or Overleaf; and how
   figures are produced (scripts in the repository, reading the saved results).

## 6. What this session delivers

1. `docs/thesis/OUTLINE.md`: the chapters Omri chose, each with a paragraph on its argument, its
   figures and tables, and their status (ready from saved results / needs a figure script / needs an
   experiment Omri has not approved).
2. `docs/thesis/SOURCE_MAP.md`: for every planned figure, table and number, the file it comes from.
3. `docs/thesis/WRITING_PLAN.md`: the order of writing, with Omri's deadlines, and which chapters go to
   the advisors first.
4. Only after Omri approves the outline: a LaTeX skeleton (front matter as in the reference, empty
   chapters with headings), if he chose LaTeX in the repository.

Commit and tag each of these as its own stage (`feedback-commit-per-stage`). `HISTORY.md`, `PROGRESS.md`
and `LESSONS.md` are CRLF and hold other sessions' uncommitted text: stage only your own text (see how
Step 539 was staged, `git show cgcp-freeze-v1 --stat`).

## 7. Do not

- Start experiments, read benchmark labels, or change frozen files.
- Push, upload or send anything (emails to advisors included) without Omri's explicit yes.
- Run `git sparse-checkout add/set/reapply`.
- Copy text from the reference thesis or from paper PDFs into the thesis.
- Write whole chapters before the outline is approved.

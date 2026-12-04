# Thesis outline (working document)

Draft 1, 2026-12-04, for Omri. It follows the planning session that started from `NEXT_AGENT_PROMPT_2026-12-03.md`.
- **Chapters 1-6 are planned in detail.** They rest on material that is not expected to change.
- **Chapters 7-9 are placeholders** until the confirmation test.
- **Numbers.** Every number on this page comes from a saved file. `SOURCE_MAP.md` gives the file and the key. The thesis
  will take each number from a script, not from this page.

## Decisions so far (Omri, in this planning session, 2026-12-03 and 2026-12-04)

- **Degree:** M.Sc., Tel Aviv University, Faculty of Engineering, School of Electrical Engineering.
- **Language:** English body. A Hebrew abstract, supervisors page and title page go at the back, as in the reference
  thesis.
- **Where the text lives:** Overleaf. Figures and numbers are made by scripts in this repository (`WRITING_PLAN.md`).
- **Deadline:** none set.
- **Structure:**
  - The thesis is about step-level localization.
  - The answer-level work is a short preliminary chapter.
  - Fusion with a process reward model (PRM) is an extension.
- **Order:** start with the literature survey and the theory, the parts that are clear and will not change. Results,
  conclusions and extensions wait, and the results chapters wait for the confirmation test.
- **Advisors:** they see this outline first, then one chapter, then the whole thesis.
- **Paper:** possibly later, not now.

## Two refinements to approve

In the structure I showed you, related work sat inside the introduction (as in the reference), with an experiments
section after each part. I propose two changes:
1. **Related work as its own chapter (Chapter 2).** There are six lines of prior work and two benchmarks, and the
   comparison by access level (Table 2.1) needs room. The introduction keeps a one-page summary that ends at the gap.
2. **One experiments chapter (Chapter 7).** The step-level part is one method on two benchmarks. The preliminary chapter
   keeps its own short results.

## Rules for the text

- **No internal version or arm names.** Each method is described by what it does. `SOURCE_MAP.md` keeps the internal
  ids for traceability.
- **Numbers come from scripts.** Each number goes from a saved file through a script into `numbers.tex`
  (`WRITING_PLAN.md`).
- **Development evidence.** Both halves of both benchmarks were read many times. Until a confirmation test runs on
  untouched data, the text says "development results" and states how many variants were tried.
- **Borrowed ideas** are described as adaptations, with the citation. We do not claim the author's method.
- **Separate panels** for methods with different access: label-free, calibrated with labels, supervised.
- **Answer-level fusion.** The tested combination rules are close to each other. The text says so, without concluding
  that weights cannot matter.

## Working title

The title registered in February 2026 begins "Unsupervised Hallucination Detection in Large Language Models using
Ensemble Output Stati…".
- The saved mail (`docs/meetings/Mail history.md`, line 148) cuts it off there.
- Amir answered "The title sounds good" on 2026-02-22.
- **Open:** the exact registered title, and whether it may change to name step-level localization.

## Length

About 40 body pages, like the reference (38):
- chapters 1-3: about 17 pages;
- chapter 4: about 5;
- chapters 5-6: about 13;
- chapters 7-9: the rest.

---

## Front matter (as in the reference)

Title page, supervisors page, acknowledgements, contents, and lists of figures, tables and abbreviations. There is no
list of publications yet.

**Open:** the names on the supervisors page. The saved mail of 2026-02-16 mentions a form to appoint Amir, and Ofir and
Bracha advise as well.

## Abstract

Written last, on one page, in the reference's order: motivation, the gap, the idea, the method, the results. The Hebrew
abstract translates it.

---

## Chapter 1. Introduction (about 4 pages)

**Argument.** Language models solve math problems step by step, and an answer can look right while one of its steps is
wrong. Finding that step helps to check answers, to give feedback, and to train models on the process rather than only
on the outcome. The usual tool, a process reward model, is trained on step-level labels and has to be retrained for a
new domain. We ask how far one can get with no correctness labels at all.
- A standalone model reads the given answer once, and we use only its token probabilities.
- Our method treats each telemetry channel as a noisy expert whose quality is unknown.
- It combines the channels with spectral unsupervised ensemble learning, adapted to steps.
- It turns the combined score into decisions with a threshold calibrated on synthetic errors.

PRMBench is the primary benchmark, and ProcessBench the second.

**Sections.**
- 1.1 Motivation: errors inside reasoning chains; why locate them; why without labels.
- 1.2 The task: detect and locate the erroneous steps of a given answer, including the decision that an answer has no
  error. The access is one teacher-forced pass of a standalone model, its top-k log-probabilities, and no labels.
- 1.3 Existing approaches in one page, ending at the gap (details in Chapter 2).
- 1.4 Our approach and contributions.
- 1.5 Organization of the thesis.

**Draft contributions** (to be fixed after the confirmation test):
1. Label-free step localization, posed as unsupervised ensemble learning over the telemetry channels of one standalone
   model.
2. Adaptations of spectral fusion to dependent, position-dependent step channels: dataset-level rank normalization, a
   step-position correction, and label-free weights.
3. Label-free decisions: a per-answer gap rule for how many steps to flag, and a dataset-level threshold calibrated on
   synthetic prefix pairs.
4. A matched evaluation on PRMBench and ProcessBench, with an ablation of each change and comparisons grouped by access.

**Figures.**

| item | content | status |
|---|---|---|
| Fig. 1.1 | One answer: its steps, the per-step score and the flagged step | script. It shows a development example with its label, so the script needs your OK |
| Fig. 1.2 | The method in one picture (shared with Chapter 6) | diagram |

**Open.** The method's development gain over its earlier version is on ProcessBench: +3.26 F1. On PRMBench it is +0.12,
which is not significant. How the introduction presents the two benchmarks depends on that, and on the confirmation
test.

---

## Chapter 2. Related work (about 6 pages)

**Argument.** Prior work on finding errors in reasoning differs mainly in what it needs.
- **Supervised process reward models and trained critics** need step labels, written by people or produced by many
  extra generations.
- **LLM judges** need a strong model and long generated critiques.
- **Uncertainty methods** based on token probabilities need no labels. But most of them score whole answers or the
  onset of a hallucination, not the steps of a given solution.
- **Calibration methods** set a decision threshold, using labelled calibration data.
- **Unsupervised ensemble methods** combine experts without labels. Recent methods use this to combine LLM judges when
  choosing among answers, but none of them combines one model's step telemetry to locate errors.

**The gap.** We know of no work that locates erroneous steps without labels and without training, from one pass of a
standalone model, by combining its telemetry channels, with a label-free rule for "no error". The two closest papers
each miss part of this:
- **Mind the Gap** uses one channel, and sets its threshold with labels.
- **uPRM** needs no labels, but it trains a model.

The chapter ends by stating this gap and checking it against them.

**Sections** (refined with the related-work notes of 2026-12-04):
- 2.1 Benchmarks.
  - ProcessBench and PRMBench (entries below).
  - Hard2Verify and Socratic-PRMBench, as external sets.
  - PRM800K and Math-Shepherd, as the step labels behind many PRMs.
- 2.2 Supervised process reward models and critics.
  - Qwen2.5-Math-PRM and its lessons paper. Its 7B PRM starts from our scoring model.
  - PRISM (entry below), R-PRM and ARES.
  - The critic LLMs evaluated in ProcessBench. Our scoring model scores 19.9 there when used as a critic
    (paper-reported).
- 2.3 Label-free step verification: uPRM, and Mind the Gap (entry below).
- 2.4 Uncertainty from token probabilities, mostly at the answer level.
  - Single pass: EPR (entry below), Spilled Energy, EDIS, the area under the entropy curve, and HALT (supervised).
  - Sampling and internal states: semantic entropy, its probes and semantic energy; LapEigvals and LOS-Net. LOS-Net
    gives the black, gray and white box taxonomy of access.
- 2.5 Calibrated decisions: CROP (entry below), inference-time conformal reasoning, conformal risk control and
  Learn-then-Test.
- 2.6 Label-free ensembling.
  - Dawid-Skene, the spectral meta-learner and L-SML (theory in Chapter 3); deep variants (RBM, DEEM).
  - FUSE, CARE and an Ising model over judges. These combine LLM judges, mostly to choose among answers.
  - FUSE is from the same spectral lineage as L-SML, and the chapter states how our target differs.
- 2.7 Change detection in sequences: CUSUM, Bayesian online change-point detection, and onset detection for
  hallucinations.
- 2.8 The gap.

**The six papers you named.** All published numbers are paper-reported and not matched to our data.

| paper | what it does | target | access and supervision | relation to our method |
|---|---|---|---|---|
| ProcessBench (Zheng et al., arXiv:2412.06559v4) | 3,400 solutions, each with the earliest erroneous step marked by experts, or none. GSM8K 400; MATH, OlympiadBench and Omni-MATH 1,000 each | The earliest erroneous step, or -1. F1 per subset (the harmonic mean of the accuracy on erroneous and on clean solutions), averaged over the four subsets | Published PRMs tune their thresholds on GSM8K labels | Our second benchmark. Our F1 uses the same aggregation over subsets, and our threshold uses no labels |
| PRMBench (Song et al., arXiv:2501.03124, ACL 2025) | 6,216 problems and 83,456 step labels. GPT-4o injects errors of nine classes into correct PRM800K solutions | Validity of each step. PRMScore is the mean of F1(valid) and F1(error), pooled over non-control steps | - | Our primary benchmark. PRMs trained on PRM800K have seen the source solutions |
| PRISM (Agrawal et al., arXiv:2606.09078v1) | Fine-tunes Qwen2.5-Math-PRM-7B with a pairwise loss on step pairs that share a prefix, so that plausible wrong steps get less credit | A reward per step | Supervised (PRM800K human labels). Needs the PRM's weights; no checkpoint is released | A supervised PRM, shown as context in its own panel. In our reproduction, a label-chosen shift of the base PRM's threshold recovers most of its PRMBench gain: 68.26, against its reported 68.0 and a base of 65.49. PRISM's own numbers come from an explainer, so verify them in the PDF |
| CROP (Cheung et al., arXiv:2605.30085v2) | Cuts each answer at the first step whose risk score exceeds a threshold. The threshold comes from conformal risk control on labelled data, so that P(the kept prefix contains an error) ≤ alpha | One certified prefix per answer | A labelled calibration set. The risk score is a PRM, or a regression trained on step labels | The closest calibrated decision. Our ProcessBench rule has the same first-crossing form, but uses no labels and gives no guarantee. Its labelled calibration applied to our earlier score gives 44.13 (alpha .2), against our label-free 43.34 (test) |
| EPR (Moslonka et al., arXiv:2509.04492v2) | EPR is the mean top-K entropy over a generated answer, with no labels. WEPR is a logistic regression on per-rank entropy terms | The final answer, on short factual QA | Black box (API top-K), one generation. WEPR is trained on a judge's labels | The single-pass entropy baseline at the answer level. We score the steps of a given answer, teacher-forced, and combine 16 channels without labels |
| Mind the Gap (Chen et al., ICML 2026) | Treats negative top-20 entropy as evidence, smooths it, and scores a trace by its largest drops. The drop points to the step | An answer score and the first erroneous step. It reports located-step accuracy on erroneous traces only, not ProcessBench F1 | Gray box, one pass. The score uses no labels, but the threshold is set with labels on half the test data | The closest label-free, single-pass, step-level competitor. We combine 16 channels, set the threshold without labels, and are also scored on clean answers |

**Published numbers are not matched to ours.** All 36 published rows in our comparison file are on the full
benchmarks, while ours are on one half.
- Published PRM thresholds are set with labels. For example, the native Qwen2.5-Math-PRM-7B scores 72.94 on all of
  ProcessBench with its tuned threshold, but 34.8 with a label-free threshold.
- A truly matched supervised row would score the native PRM on the same halves. That is a run you have not approved.

**Tables.**

| item | content | status |
|---|---|---|
| Table 2.1 | Methods by access: training labels, calibration labels, model access, extra inference, output, benchmarks, published numbers (context only, not matched) | ready from the notes above, once the missing papers are read (`WRITING_PLAN.md`, Stage 1) |

**Open.** Several explainers and the parity study were written for the earlier framing, which boosted a PRM with
telemetry. Their "relation to ours" text does not describe the standalone method, so it must be rewritten, not copied.

---

## Chapter 3. Background (about 7 pages)

**Argument.** The method rests on two pieces of background:
- what a scoring model's next-token distribution says about the text it reads;
- how unsupervised ensemble learning estimates the quality of experts from their agreement alone.

This chapter sets the notation and defines the telemetry families. It presents the spectral meta-learner, its use of the
third moment, and its extension to groups of dependent experts, each with its assumptions. It ends with where our data
depart from those assumptions, which is why the thesis says "adapted from".

**Sections** (order adapted from the theory notes of 2026-12-04):
- 3.1 Setting and notation.
  - Steps are the instances, pooled over answers. Y = +1 marks an erroneous step; b is the class imbalance.
  - The channels X_1..X_16, with sensitivity, specificity and balanced accuracy, and the covariance R and third-moment
    tensor T.
  - Resolve the symbol clashes before writing: alpha and delta each have two or three meanings across the two papers
    and our code.
- 3.2 Token telemetry.
  - Entropy of the top-k distribution, surprisal of the provided token, margins and tail mass, the change of the
    distribution between tokens, and a change-point probability.
  - How one value per step is read from its tokens.
- 3.3 The Dawid-Skene model.
  - Experts are independent given the class. Given their parameters, the maximum-likelihood label is a weighted vote.
  - EM fits it, and its only guarantee is a local maximum. The model is a mixture of two product distributions.
- 3.4 The spectral meta-learner (Parisi et al., 2014).
  - Off the diagonal, the experts' covariance has rank one, with a factor proportional to (2 x balanced accuracy - 1).
  - The sign comes from assuming that most experts beat chance.
  - It ranks experts and gives a weighted vote.
- 3.5 The class prior from the third moment (Jaffe et al., 2015).
  - Given b, the second moments give each expert's sensitivity and specificity.
  - The third-moment tensor gives b, at the O(1/sqrt(n)) rate.
- 3.6 Dependent experts: L-SML (Jaffe et al., 2016).
  - Latent group variables. Within a group, experts are independent only given their group variable.
  - A determinant test and a score matrix find the groups, and a residual chooses their number.
  - Two levels of the spectral meta-learner give the weights. The paper's final prediction is non-linear.
- 3.7 From votes to continuous scores.
  - If continuous channels are independent given a binary class, their covariance is still rank one off the diagonal.
    This is our own short derivation, marked as such.
  - The optimality of the vote weights is lost.
  - A monotone map of each channel keeps the independence; a per-answer z-score does not.
- 3.8 Assumptions and our data (Box 3.1).

**Figures and boxes.**

| item | content | status |
|---|---|---|
| Table 3.1 | The telemetry families, with one formula each | text, written from the feature code |
| Fig. 3.1 | Correlations of the 16 step channels on development steps, ordered by their L-SML groups | script (saved telemetry, no labels) |
| Box 3.1 | Each assumption next to what our data show (below) | partly ready; one row needs a measurement |

**Box 3.1 (planning view).**

| assumption | what our setting shows | status |
|---|---|---|
| Experts are independent given the class | Measured only for the PRM-fusion configuration: the within-class part is .82 to 1.00 of the off-diagonal covariance, over 15 dev cells. So independence fails badly there. No such measurement exists for the method's 16 channels. | a label-using dev diagnostic for the 16 channels needs your OK |
| One binary class per instance | Steps also carry position trends, which compete with the error for the shared factor. ProcessBench labels steps only up to the first error. The method uses no posterior, prior or maximum-likelihood rule. | text |
| Independent instances | The steps of one answer share the question and context, and errors propagate. The effective sample size is probably closer to the number of answers than to the number of steps; this is an inference, not a measurement. | text |
| Binary votes | The channels are continuous. The second-moment structure survives (3.7), but the optimality of the weights does not. | text |
| Most experts beat chance (the sign) | The 11 token channels have hand-set risk signs, a protocol choice. The 5 step channels are risk-oriented by construction: higher means more surprise or uncertainty. Sign rules within and across groups follow, and all 16 fitted weights are positive. | text |

**Open.**
- **Versions.** The repository's full texts are the arXiv versions (Jaffe 2015: arXiv:1407.7644v2; L-SML:
  arXiv:1510.05830v2). Check lemma and equation numbers against the proceedings before citing.
- **Missing papers.** Parisi 2014 and Dawid-Skene 1979 are not in the repository, and so far they are known only through
  Jaffe's papers.

---

## Chapter 4. Preliminary study: answer-level detection (about 5 pages)

**Argument.** Before locating steps, we asked whether a label-free combination of telemetry features detects wrong final
answers.
- **Data.** A frozen benchmark of 24 dataset-model cells (9 question answering, 15 math), with 48,607 answers.
- **Level.** The label-free combinations reach a cell-average AUROC of about 0.77-0.78.
- **Rules are close.** The 13 combination rules on the release leaderboard lie within 1.4 points (0.767 to 0.781). An
  equal average over feature families is second.
- **Orientation matters.** Estimating each feature's orientation from the data beats hand-set signs: 0.774 vs 0.757,
  better in 20 of 24 cells.

Two lessons carry over to the steps: orientation and normalization matter, and a learned combination must be compared
with simple averages under the same protocol. A score for the final answer also cannot say where the error is, which
motivates the rest of the thesis.

**Sections.** 4.1 The cells, features and access; 4.2 The combination rules; 4.3 Results; 4.4 What carries over.

**Tables and figures.**

| item | content | status |
|---|---|---|
| Table 4.1 | The 13 rules: cell-average AUROC with 95% CI | ready |
| Fig. 4.1 | Per-cell gain of estimated over hand-set orientation | script |

**Open.**
- **One release and one method of record.** The frozen 24-cell report gives IU-PCR 0.7741, and the later release
  leaderboard gives 0.7761 under the same method name. The chapter should use one of them.
- **Numbers not to reuse.** This session's survey flagged three numbers from earlier advisor material as not reusable:
  the MATH-500 94.4 headline, the "LapEigvals 72.0" comparator, and a "+8.7 pp" gain. The chapter takes its numbers
  only from the frozen release.

---

## Chapter 5. Problem formulation (about 3 pages)

**Argument.** This chapter states the step-level task, so that every later choice can be checked against it: what the
method sees, what it outputs, how the output is scored, and which data were used to develop it.

**Sections.**
- 5.1 Access.
  - A given question and answer. A standalone scoring model (Qwen2.5-Math-7B-Instruct) reads both once, teacher-forced.
  - We keep the top-k log-probabilities at every token.
  - No correctness label is used for fitting or calibration.
  - The whole answer and the unlabeled development set are available (offline, not streaming).
- 5.2 Outputs. ProcessBench: the index of the first erroneous step, or "no error". PRMBench: a correct or erroneous
  decision for every step.
- 5.3 Measures.
  - ProcessBench F1: per subset, the harmonic mean of the accuracy on erroneous answers and on correct answers, then
    the mean over the four subsets. This is the official aggregation, and our code uses it.
  - PRMScore: the PRMBench measure, which averages the F1 on correct steps and on erroneous steps.
  - Within-answer AUROC, as a diagnostic.
  - A paired bootstrap over question groups (2,000 draws). The bar is a one-sided share below 5%.
- 5.4 Data and splits.
  - Table 5.1.
  - PRMBench's 6,969 records are 6,216 raw answers, less 5 duplicates, plus 758 correct controls. The official code
    leaves the controls out of the pooled counts.
  - Question groups keep the versions of one question in the same half.
  - The corrected PRMBench labels: error steps are numbered from one.
- 5.5 Development and confirmation: what was read, how often, and the plan for an untouched test.

**Tables.**

| item | content | status |
|---|---|---|
| Table 5.1 | Answers / question groups / steps per half. ProcessBench: 1,695 / 1,423 / 12,703 (dev) and 1,705 / 1,419 / 12,994 (test). PRMBench: 3,499 / 354 / 47,593 (dev) and 3,470 / 353 / 46,610 (test) | ready |

**Open.** Check the official PRMScore definition in the PRMBench paper before writing 5.3. The paper is not yet in
`papers/`. Our code computes both F1s with `spectral_utils/prmbench.py`, a port of the official evaluator, and averages
them with equal weight (`spectral_utils/ssl_eval.py`, line 51).

---

## Chapter 6. Proposed method (about 10 pages)

**Argument.** The method has one score and one threshold.
- **Channels.** Each step gets 16 telemetry channels.
- **Normalization.** Each channel is mapped to a normal scale by its rank among the development steps. Three surprise
  channels are first corrected for the step's position in the answer.
- **Score.** The step score G is a weighted sum of the 16 channels. The weights come from L-SML, fitted once on the
  development steps without labels.
- **Threshold.** tau is calibrated without labels on synthetic prefix pairs.
  - We take a development answer and change one step: a number moved by ±1, or a step taken from another answer to the
    same question.
  - tau is the value that best separates the changed prefixes from the original ones, under the benchmark's own
    measure.
- **ProcessBench decision:** the first step with G > tau, or "no error".
- **PRMBench decision:** a step is flagged when the gap rule selects it within its answer and G > tau.

The parts come from earlier work, and the contribution is how they are adapted and put together. Each change replaces a
simpler choice, and Table 6.3 shows what each buys, on which data, and how sure we are.

**Sections.**
- 6.1 Overview (Fig. 6.1).
- 6.2 From tokens to steps: the 16 channels (Table 6.1) and the top-10 readout.
- 6.3 Dataset-level rank normalization.
- 6.4 Position correction of the surprise channels (Fig. 6.2).
- 6.5 Label-free weights: the L-SML groups and weights (Table 6.2), and what we changed in L-SML.
- 6.6 How many steps to flag in an answer: the gap rule.
- 6.7 The synthetic threshold (Fig. 6.3, Fig. 6.4).
- 6.8 The decision rules for the two benchmarks.
- 6.9 What the method relies on.
- 6.10 Ablation of the changes (Table 6.3).
- 6.11 Alternatives that did not help: short, with pointers. Your call whether it stays here.

**The 16 channels** (Table 6.1). The thesis gives them descriptive names, and their definitions will be written from the
feature code. Internal names:
- **Eleven token channels,** each read out per step from its top-10 token values: `q15_H1`, `q15_VE1`,
  `chosen_surprisal`, `logprob_margin`, `true_tail50`, `energy_level`, `energy_innovation`, `top15_turnover`,
  `top50_js`, `dominant_freq16`, `bocpd_p0`.
- **Five step channels:** `realized_z`, `realized_drv`, and the three digit channels `digit_alternative`, `digit_spread`
  and `digit_alternative_innovation`. The digit channels stay in this line (Omri, 2026-09-30).
- **Two readouts differ from the top-10 rule.** The digit channels take the mean of their top 2 values in the step, on
  digit tokens only. `realized_z` sets step 0 to the mean of the answer's other steps.
- **The three surprise channels** that get the position correction: `chosen_surprisal`, `realized_z` and
  `realized_drv`.

**What we changed in L-SML (6.5).** These are adaptations, so the text says "adapted from" (sources in
`SOURCE_MAP.md`, rows M6.6-M6.9):
- **Continuous channels** instead of ±1 votes. Rank normalization sets each channel's scale, because the fit itself
  does not standardize.
- **Weights from the leading eigenvector** of the covariance with its diagonal set to zero, at both levels, not from a
  rank-one completion. This eigenvector is known to pull the weights toward equal; the unbiased completion scored worse
  on the development data.
- **A linear score.** Each weight is the group's weight times the channel's weight within its group. The paper's
  non-linear two-level prediction is not used, and neither are the class prior or a posterior.
- **One fit per benchmark,** on all development steps pooled. The groups (4 or 6) are chosen by the paper's residual,
  over 2 to 8 groups.
- **A scale detail.** The loading scale used inside that residual is off by a factor sqrt(lambda_1) from the paper's
  Lemma 1. It can change the choice of groups, not the weights.
- **Orientation.** Hand-set risk signs for the token channels; the step channels are risk-oriented by construction.
  Then come the majority rule (most experts beat chance) and a global sign check. All 16 fitted weights are positive.

**Figures and tables.**

| item | content | status |
|---|---|---|
| Fig. 6.1 | Pipeline: telemetry, 16 channels, rank normalization and position correction, weighted score G, gap rule and threshold, decisions | diagram |
| Table 6.1 | The 16 channels: name, family, token or step level, definition | ready (definitions from the feature code) |
| Fig. 6.2 | Median within-answer z of the three surprise channels by step position, both benchmarks | ready (frozen parameters); script |
| Table 6.2 | L-SML groups and weights: 4 groups on ProcessBench, 6 on PRMBench | ready |
| Fig. 6.3 | Synthetic calibration: the pseudo-measure against beta, with the chosen beta and tau | ready; script |
| Fig. 6.4 | How many synthetic pairs the threshold needs | ready (measured for the earlier version); script |
| Table 6.3 | Ablation of the changes (below) | ready, except the rows marked "experiment" |

### Table 6.3: ablation of the changes (planning view)

All rows are development evidence unless marked "test". "The earlier version" is the same pipeline before the latest
change: no position correction, the gap rule on both benchmarks, and its own synthetic threshold. Files and keys:
`SOURCE_MAP.md`, rows A1-A9.

| | change | what it replaces | evidence | status |
|---|---|---|---|---|
| A1 | Read each token channel per step from its top-10 token values | one token per step; contiguous windows; a whitened series | Older contract (Qwen3-4B/8B scoring, 8 ProcessBench cells, 4,442 erroneous answers, accuracy of the located step without an answer gate): 1 token 20.42; top-10 35.92; top-20 37.01; the best contiguous window about 30. Naming the **longest step**, with no score at all, gives 31.78. So most of the top-K effect is step length, and the readout's margin over that heuristic is 4.1 points. | historical; checking it under the current scoring model is a new experiment |
| A2 | Fit the normalization and the weights once, on the development set | a fit per answer | External check, older contract: a per-answer L-SML loses to its own equal-weight control on Socratic-PRMBench, -1.285 [-1.894, -0.665] (Qwen3-8B) and -1.087 [-1.854, -0.313] (QwQ-32B). A dataset-level step L-SML beats its equal-weight controls after correction, across the 18 primary contrasts on both backbones. | historical |
| A3 | A dataset-level score decides "no error" | ranking within the answer only, which flags a step in every answer | ProcessBench **test**, the earlier version, one look declared in advance (2026-11-19): F1 0.00 without a threshold, 43.34 [40.21, 45.87] with the synthetic threshold | ready |
| A4 | L-SML weights | the plain mean of the same 16 normalized channels, at a matched count | ProcessBench +4.37 [+2.22, +6.52] dev, +2.42 [+0.63, +4.27] **test**. PRMBench +0.90 [+0.57, +1.22] dev, +0.90 [+0.57, +1.24] **test** | ready at the matched count. Under the method's own threshold: experiment, not run |
| A5 | The gap rule on PRMBench | the threshold alone; the first crossing; the peak step | PRMScore: method 69.03; threshold alone 66.64; first crossing 63.44; peak 65.28. The count rule (older telemetry, 6,211 answers): gap 67.57 against an 80th-percentile rule 65.38, +2.19 [+1.74, +2.63]; against a constant 2 steps 67.92, -0.35 [-0.71, +0.01]; the oracle count 71.73. The cap of ceil(n/2) was chosen knowing PRMBench's count structure, and without it the gap rule gives 57.8. | ready; the count study is historical |
| A6 | Threshold from synthetic prefix pairs | no threshold; a label-free prevalence gate; the true prevalence (oracle); a threshold calibrated with labels (CROP-style); the threshold chosen on labels | The earlier version. ProcessBench **test**: synthetic 43.34; none 0.00; prevalence gate 38.97, so +4.36 [+1.72, +6.88]; true prevalence 41.06, so +2.28 [+0.27, +4.26]; calibrated with labels: 44.13 (alpha .2), 43.71 (.304), 35.13 (.1), 24.47 (.05). ProcessBench dev: the threshold chosen on labels gives 44.28, against 43.64 synthetic. PRMBench **test**: 68.56 against 68.17 without a threshold, +0.39 [+0.00, +0.79]; prevalence gate 65.62 | ready |
| A7 | Calibrate on all host answers, with prefix pairs, at least 200 pairs | clean host answers only (oracle); full-answer pairs; fewer pairs | Clean prefix hosts, ProcessBench: -3.52 [-5.37, -1.96] in sample, -1.54 cross-fitted; 49 or 50 of 50 random subsets of the same size do at least as well. Full-answer pairs fall below the prefix design in every cell (PRMBench, cross-fitted: oracle hosts 66.92, prefix design 68.94). Budget: with 200 pairs the median ProcessBench test F1 is 43.29, and 96.5% of draws beat the prevalence gate; with 25 pairs, 61% | ready |
| A8 | Position correction of the three surprise channels | the uncorrected channels; a zero table (the answer's z only); noise in place of the channels (placebo) | ProcessBench F1: method 46.90; uncorrected 42.03, so -4.87 [-7.29, -2.48]; zero table 44.06, -2.84 [-4.93, -0.95]; noise 46.81 to 47.33, -0.09 to +0.43. PRMScore: method 69.03; uncorrected 68.91, -0.12; zero table 68.48, -0.55 [-0.80, -0.32]; noise 67.94 to 68.27, -0.77 to -1.09 | ready |
| A9 | On ProcessBench, take the first step with G > tau | the gap rule and G > tau | At the same tau: +1.01 [-0.65, +2.58]. The calibration picks a higher tau for the first crossing (beta .23, against .52 for the gap rule), and that accounts for about +2 | ready |

**Reading of A8 and A9.**
- **ProcessBench.** The gain does not come from the position correction, because noise in its place gains as much. It
  comes from the refitted weights: the dominant-frequency channel drops from 0.184 to 0.035, and the digit channels rise
  from 0.707 to 1.069 in total. It also depends on where tau lands. The pseudo-measure is flat near its maximum, so tau
  is weakly determined.
- **PRMBench.** The corrected channels carry information, since noise loses about a point. But the gain over the
  earlier version is small: +0.12, not significant.
- **Framing (Omri, 2026-12-03).** The thesis does not present the ProcessBench gain as an effect of the correction.

**Overall (dev).**
- ProcessBench: 46.90 against the earlier version's 43.64, +3.26 [+0.93, +5.62], with a one-sided share of .003.
- PRMBench: 69.03 against 68.91, +0.12 [-0.05, +0.30], with a share of .095.
- The rule was picked among about 10 variants on the dev half, and the checks scored 18 more (11 on ProcessBench, 7 on
  PRMBench).

### 6.9: what the method relies on

1. **Signal.** The telemetry channels of one standalone model carry information about step errors. In its estimated
   orientation, each channel ranks erroneous steps above correct ones better than chance.
2. **Shared structure across answers.** One reference distribution and one set of weights, fitted on unlabeled
   development steps, suit new answers from the same benchmark. This needs unlabeled data from the same distribution.
3. **Approximate group structure.** Given the step's correctness, the channels are dependent within groups and much
   less across groups. We use this as a weighting principle, because the assumptions do not hold exactly (Box 3.1).
4. **Synthetic errors resemble real ones for the threshold.** A number moved by ±1, or a step taken from another answer,
   shifts the score the way a real error does.
5. **The position effect is a shared offset.** The surprise channels' dependence on step position is the same across
   answers, so it can be subtracted.
6. **Offline access.** The whole answer and the unlabeled development set are available; this is not streaming
   detection.

**Open.**
- **Two ablation rows need runs you have not approved:**
  - L-SML against the plain mean, under the method's own threshold;
  - the global score without the dominant-frequency channel, which is the direct test of the ProcessBench mechanism.
- **Older contracts.** The readout and per-answer evidence (A1, A2) come from older contracts. Either the text says so,
  or they are re-run under the current scoring model, which is a new experiment.
- **Orientation.** The text must say that the token channels' risk signs are set by hand. At the answer level,
  estimated signs beat hand-set ones (Chapter 4), so a reader may ask why the step level keeps hand-set signs. The fit
  agrees with all 16 signs, since every weight is positive.
- **6.11:** a short section, a later appendix, or out.

---

## Chapter 7. Experiments (placeholder: waits for the confirmation test)

Planned questions, each with its competing methods and measures stated before the results:
1. On untouched data, does the method beat its earlier version and the label-free baselines (no threshold; a prevalence
   gate)?
2. How does it compare with methods that use labels, each in its own panel? These are a threshold calibrated with labels
   (CROP-style) and supervised PRMs (published numbers, as context, not matched).
3. PRMScore by PRMBench error category.
4. Transfer to Hard2Verify and Socratic-PRMBench, if you approve it.
5. Cost: one teacher-forced pass, and no generation.

**Status.** The confirmation protocol draft was written for the secondary candidate.
- It needs a revision for the primary rule, your approval, and your choice of untouched data.
- Its power estimate: at about 1,700 answers, a true gain of +1.5 F1 is detected with probability 44%. 80% needs about
  4,700 answers.

---

## Chapter 8. Extension: fusion with a process reward model (placeholder)

Candidate content: adding one PRM's step scores as channels of the same label-free fusion, with one PRM per benchmark
cell.
- **Development evidence.** The frozen recipe of this line reaches PRMScore 71.44 (Qwen-7B PRM), 72.58 (Qwen-72B), 69.94
  (PURE) and 67.88 (RLHFlow).
- **No transfer to Hard2Verify,** where the label-free count under-estimates the error rate.

To plan later. Your stated preference is the telemetry-only method when it works.

---

## Chapter 9. Conclusions and future directions (placeholder)

A summary, then future directions as named paragraphs. Candidates:
- localization as the "where" signal for reinforcement learning: a verifier says whether, and our localization says
  where;
- onset memory in the telemetry;
- transfer to new benchmarks and models.

---

## References; Hebrew abstract, supervisors page and title page

---

## What stays out (proposal)

- **The project's chronology and internal versions.** If you want traceability, a table of internal ids can go in an
  appendix later.
- **Tasks outside the scope:** retrieval-augmented grounding, GPQA, multi-hop QA, agents.
- **Best-of-N framing.** FUSE already published label-free ensembling for that use.
- **The many negative results,** except where they are an ablation row or a line in 6.11.

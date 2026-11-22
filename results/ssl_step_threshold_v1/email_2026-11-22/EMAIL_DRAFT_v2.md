**Subject:** Label-free "no error" decision: a second head with self-supervised threshold calibration

Hi Bracha and Ofir,

**TL;DR**

a. We added a second head to L-SML + GAP. It decides, without labels, whether an answer contains an error at all, so an answer can now get zero flagged steps.
b. Its threshold is calibrated self-supervised (SynCal), on corrupted copies of a few hundred answers from the dataset itself.
c. Telemetry only, without the PRM.
d. On the ProcessBench test set it beats a label-free answer-level gate; on PRMBench it keeps PRMScore slightly above L-SML + GAP.
e. A few hundred corrupted answers are enough for the calibration.
f. Calibrating on synthetic data does as well as CROP's labelled calibration on the same score. On PRMBench we match PRISM, a PRM retrained with human labels.

**The problem**

GAP always flags at least one step per answer. It can never say an answer is correct, so on ProcessBench its F1 alone is 0.

**The new structure: two heads on the same telemetry**

Both heads start from the same matrix: one row per step (all steps of all answers in the dataset) and 16 telemetry columns from the standalone model (11 token-level channels, each read out over the step's tokens, plus 5 step-level channels). The heads differ only in how the columns are normalized, and therefore in the question each one answers.

| | **Head 1: location** (what we had all along: L-SML + GAP) | **Head 2: decision** (new) |
|---|---|---|
| Question it answers | Where in the answer is the error? | Is this step unusual for this dataset? |
| Input matrix | Steps x 16 telemetry columns | The same matrix |
| Normalization | z-score of each column within each answer, against the other steps of the same answer | Rank-transform of each column against all steps in the dataset, mapped to a standard normal; no within-answer normalization, so answer-level information is kept |
| Model fitted | L-SML (unsupervised) | A separate L-SML (unsupervised) |
| Output score | Step score s1 | Global step score s2 |
| How the output is used | GAP sorts each answer's steps by s1 and cuts at the largest gap; steps above the cut are the candidates | A candidate stays flagged only if its s2 is above a threshold τ; an answer with no remaining candidate gets zero flags |
| Consequence | Ranks steps inside an answer well, but cannot tell whether the answer as a whole is clean | Keeps answer-level information |

How they combine:

a. Head 1 restricts flags to steps that stand out within their answer.
b. Head 2 decides how many of them, possibly zero, are real. It does not move the location; it only filters head 1's candidates.
c. Both L-SML fits are done separately for each model and benchmark.

**Self-supervised calibration of τ (SynCal)**

τ is the only parameter. We choose it without labels:

1. Take a few hundred answers from the dataset. In each, corrupt one step k: either change a number in the step, or replace the step with a step from another answer to the same question.
2. Run the same model, teacher-forced, on each corrupted answer to get its telemetry.
3. Each answer gives a pair of equal length: steps 0..k of the original (treated as clean) and steps 0..k of the corrupted copy (known error at step k).
4. Run both heads on the pairs and pick τ that maximizes the official metric on them (F1 for ProcessBench, PRMScore for PRMBench). τ is searched as a quantile of the s2 scores of head 1's candidates in the clean prefixes.
5. Apply the two heads with this τ to the whole dataset.

The synthetic pairs play the role of a labelled set: we know where the error is because we put it there. No real label is used at any step.

**Results**

a. **Test set.** On ProcessBench, L-SML + GAP + SynCal beats the label-free answer-level gate. On PRMBench it keeps PRMScore slightly above L-SML + GAP.

[Figure 1: fig1_test_results.png]

b. **How many corrupted answers are needed.** We learned τ on half of the questions and evaluated on the other half, at different numbers of corrupted answers. On ProcessBench, from about 400 corrupted answers the gain is positive in almost every split; on PRMBench the typical gain levels off at about 200.

[Figure 2: fig2_calibration_budget.png]

**Comparison with other methods**

a. **CROP.** CROP sets one global threshold with a labelled calibration split (conformal). We applied CROP's calibration to our own step score, so the only difference is how the threshold is chosen. On ProcessBench, CROP with labels reaches 43.7 F1 and SynCal without labels 43.3. On PRMBench, at the same prefix risk (about 30%), both keep the same share of each answer (55%). The synthetic calibration does as well as a labelled one.
b. **uPRM** (unsupervised, a trained 14B PRM) is higher on ProcessBench. The difference is in the "no error" decision on correct answers. On erroneous answers, both locate the first error about equally well.
c. **PRISM** (Qwen2.5-Math-PRM-7B retrained with human step labels) reaches 68.0 PRMScore on PRMBench. We reach 68.6 with telemetry only, no labels and no training.

[Figure 4: fig4_competitors.png]

**TPR, FPR and PRMScore** (Bracha's question)

a. PRMScore is the mean of two F1 scores over all steps: one with correct steps as the positive class, one with erroneous steps as the positive class (×100).
b. Given the share of erroneous steps p, both F1 scores depend only on TPR (correct steps kept) and FPR (erroneous steps passed as correct):
   TP = (1−p)·TPR, FN = (1−p)·(1−TPR), FP = p·FPR, TN = p·(1−FPR)
   PRMScore = 50 · [ 2TP/(2TP+FP+FN) + 2TN/(2TN+FP+FN) ]
   So every point in the TPR–FPR plane has a PRMScore, and the lines of equal PRMScore can be drawn on the plane.
c. On PRMBench p = 16%. Near our operating point, one point of TPR is worth about 0.9 PRMScore and one point of FPR costs about 0.5. Keeping correct steps counts about twice as much as catching errors, because 84% of the steps are correct.

[Figure 3: fig3_tpr_fpr_iso_prmscore.png]

At our test set's error rate, PRISM's published TPR/FPR point gives 68.6, on the same line as ours. Its published 68.0 is on the full benchmark.

**What is happening now**

a. An independent reproduction of the results on a second machine.
b. Checking whether the number of corrupted answers needed depends on the size of the dataset.

Best,
Omri

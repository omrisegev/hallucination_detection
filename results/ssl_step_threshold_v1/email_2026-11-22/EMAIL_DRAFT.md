**Subject:** Label-free "no error" decision: a second head with self-supervised threshold calibration

Hi Bracha and Ofir,

**TL;DR**
- We added a second head to L-SML + GAP. It decides, without labels, whether an answer contains an error at all, so an answer can now get zero flagged steps.
- The second head's threshold is calibrated self-supervised, on corrupted copies of a few hundred answers from the dataset itself.
- The method uses telemetry only, without the PRM.
- On the ProcessBench test set it beats a label-free answer-level gate, and on PRMBench it keeps PRMScore slightly above L-SML + GAP.
- A few hundred corrupted answers are enough for the calibration.

**The problem**
GAP always flags at least one step per answer. It can never say an answer is correct, so on ProcessBench its F1 alone is 0.

**The new structure: two heads on the same telemetry**

Both heads start from the same matrix: one row per step, for all steps of all answers in the dataset, and 16 telemetry columns from the standalone model. The 16 columns are 11 token-level channels, each read out over the step's tokens, and 5 step-level channels. The heads differ in how the columns are normalized, and therefore in the question each one answers.

a. **Head 1: where is the error? (location, as before)**
   - Normalization: each column is z-scored within each answer, against the other steps of the same answer.
   - L-SML is fitted on this matrix and gives a step score s1.
   - GAP sorts each answer's steps by s1 and cuts at the largest gap. The steps above the cut are the candidates.
   - Because of the within-answer normalization, head 1 ranks steps inside an answer well, but it cannot tell whether the answer as a whole is clean.

b. **Head 2: is this step unusual for this dataset? (decision, new)**
   - Normalization: each column is rank-transformed against all steps in the dataset and mapped to a standard normal. There is no within-answer normalization, so answer-level information is kept.
   - A separate L-SML is fitted on this matrix and gives a global step score s2.
   - A candidate from head 1 stays flagged only if its s2 is above a threshold τ. An answer with no remaining candidate gets zero flags.

c. **How the heads combine**
   - Head 2 does not move the location; it only filters head 1's candidates.
   - Head 1 restricts flags to steps that stand out within their answer. Head 2 decides how many of them, possibly zero, are real.

Both L-SML fits are unsupervised and done separately for each model and benchmark.

**Self-supervised calibration of τ (SynCal)**

τ is the only parameter. We choose it without labels:

1. Take a few hundred answers from the dataset. In each, corrupt one step k: either change a number in the step, or replace the step with a step from another answer to the same question.
2. Run the same model, teacher-forced, on each corrupted answer to get its telemetry.
3. Each answer gives a pair of equal length:
   - steps 0..k of the original answer, treated as clean;
   - steps 0..k of the corrupted answer, with a known error at step k.
4. Run both heads on the pairs. Pick τ as the value that maximizes the official metric on the pairs (F1 for ProcessBench, PRMScore for PRMBench). τ is searched as a quantile of the s2 scores of head 1's candidates in the clean prefixes.
5. Apply the two heads with this τ to the whole dataset.

The synthetic pairs play the role of a labelled set: we know where the error is because we put it there. No real label is used at any step.

**Results**

a. **Test set.** On ProcessBench, L-SML + GAP + SynCal beats the label-free answer-level gate. It also beats a gate that is given the true error rate. On PRMBench it keeps PRMScore slightly above L-SML + GAP.

[Figure 1: fig1_test_results.png]

b. **How many corrupted answers are needed.** We learned τ from half of the questions and evaluated on the other half, at different numbers of corrupted answers. On ProcessBench the gain is stable from about 400 corrupted answers. On PRMBench the typical gain levels off at about 200.

[Figure 2: fig2_calibration_budget.png]

**What is happening now**
- An independent reproduction of the results on a second machine.
- Checking whether the number of corrupted answers needed depends on the size of the dataset.

Best,
Omri

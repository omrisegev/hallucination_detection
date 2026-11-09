## 0. Reading

Cells are written Qwen-7B / Qwen-72B / PURE / RLHFlow.

**The diagnosis holds for "no error".** Once GAP can flag nothing, the recipe says "no error" on ProcessBench.
- **Answers with count 0.** Frozen C4.U gives 0.0-0.3%. The variants give:
  - GAP0-fixed: 38.1 / 33.4 / 19.3%;
  - ABS-fixed: 38.5 / 31.0 / 13.6%.

  The truth is 34.7%.
- **The recipe's own count, F1.** It moves from 1.3 / 0.9 / 0.5 / 0.0 to:
  - ABS-fixed: 66.1 / 74.0 / 33.6 / 6.2;
  - GAP0-fixed: 63.5 / 65.9 / 44.2 / 0.0.

**It does not solve the whole problem.** No variant is consistent across the four benchmarks.

- **GAP0-median** (GAP and above the cell median).
  - It is level with frozen C4.U on PRMBench (71.63 / 72.53 / 70.04 / 67.75), Socratic and Hard2Verify, within 2
    points.
  - The median floor is too low to help on ProcessBench: 49.9 / 45.1 / 8.1 / 0.0.
- **GAP0-fixed** (GAP and above the fixed-point quantile).
  - It helps ProcessBench, but loses on PRMBench (−2.7 / −1.4 / −2.2 / −2.2).
  - It loses heavily on Hard2Verify (−23.7 / −14.7 / −9.5 / +1.5).
  - It loses on Socratic Qwen-72B (−12.0) and RLHFlow (−18.9).
- **ABS-fixed** (absolute level only, no GAP).
  - It is the best on the Qwen ProcessBench cells and gains +25.8 on Hard2Verify RLHFlow.
  - It loses on PRMBench (−3.4 / −3.5 / −1.1 / −5.3), Socratic Qwen-7B (−20.2) and Socratic RLHFlow (−16.1).

**Against the references on ProcessBench.** No variant reaches the PRM alone. The closest are ABS-fixed −6.8
[−8.3, −5.3] on Qwen-7B and −4.2 [−5.3, −3.1] on Qwen-72B. No variant reaches GSP with the PRM's gate and count on the
Qwen PRMs either (ABS-fixed −3.5 and −1.6, both significant). On PURE, GAP0-fixed ties it: +1.6 [−1.3, +4.8].

**The estimation problem elsewhere is not GAP's forced flag.**
- **Hard2Verify under-count.** The estimated step prevalence stays .16-.21 against a true .40 in every variant
  (RLHFlow aside). ABS-fixed does recover the share of answers with no flag (20.9 / 35.6 / 21.5% vs 23.2% true), but
  the count per answer stays about half the truth.
- **Socratic.** The under-count stays as well (.18-.30 vs .34).
- **PRMBench.** The estimate was already close (.15-.18 vs .158), and GAP0-median keeps it.
- **RLHFlow.** It gets an estimate above .5 in several cells (.81-.85). This is the known missing label-switch guard,
  a separate problem.

**The fixed point is not a stable estimator.**
- 19 of 32 fixed-point runs stop at the 100-iteration cap.
- Most settle into a small two-value oscillation (e.g. .1113 ↔ .1122).
- Hard2Verify Qwen-7B under GAP0-fixed swings between .054 and .095.

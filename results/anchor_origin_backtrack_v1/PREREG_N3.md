# Pre-registration: N3, event-locked family profiles around the first error (H2V + PB dev)

Written 2026-12-19 22:55 UTC, BEFORE any label is read for this test. Omri approved the run (decision card, 19.12).
Prediction source: /mnt/project-files/feature_families_theory_2026-12-19/FEATURE_FAMILIES_THEORY_HE.md, section 6, N3.
CPU only, stored data, no fitting.

## Inputs
- Channels: crop_ares_v1/channels/SCORES_sa_qwen_prm_<bench>_CHANNELS.npz, `channels__N16` (16 channels, Qwen2.5-Math-7B-Instruct
  standalone telemetry). Checked label-free before writing this file: every channel is answer-z (per-answer mean 0, sd 1)
  and risk-oriented as stored (logprob_margin corr +.86 with q15_H1). Orientation is used as stored; no sign is chosen here.
- Labels: crop_ares_v1/gold/<bench>.json (`correct` per step). First error k = first incorrect step (0-based).
- Populations: ProcessBench dev (SPLIT.json, wrong answers); Hard2Verify all 181 scored answers, wrong answers.

## Families (theory doc mapping)
- level: q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level
- surprise: chosen_surprisal, realized_z, realized_drv
- change: energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0
- digits: digit_alternative, digit_spread, digit_alternative_innovation (descriptive only, no prediction)

## Computation (label-free part)
1. Position detrend: for each channel and step position p = min(j, 30), subtract the mean over ALL answers of the benchmark at p
   (no labels). This removes the shared position trend of answer-z values.
2. Family score per step = mean of its detrended channels.

## Event-locked profile (label-using evaluation)
- For each wrong answer, relative position r = j - k for r in -3..+5 (steps outside the answer are skipped).
- Profile F(r) = mean over wrong answers of the family score at r.
- CI: question-group bootstrap (PB: SPLIT group; H2V: problem id = uid without the writer suffix), 2,000 draws, seed 20261219.

## Predictions and decision rule (per benchmark)
- P1: change peaks at the onset: argmax_r F_change(r) = 0.
- P2: surprise peaks at the onset: argmax_r F_surprise(r) = 0.
- P3: level peaks after the onset: argmax_r F_level(r) in {+1..+5}.
- P4 (primary contrast): D = [mean F_level(+1..+3) - F_level(0)] - [mean F_change(+1..+3) - F_change(0)] > 0, 95% CI lower bound > 0.
- N3 SUPPORTED on a benchmark if P4 holds and at least 2 of P1-P3 hold. CONTRADICTED if the P4 CI upper bound < 0.
  Otherwise INCONCLUSIVE. Point argmax values are reported with their bootstrap share.
- Secondary (H2V only, descriptive): level after the first error, split by whether the later step is itself labeled wrong or correct
  (context contamination predicts level stays high also on correct-labeled post-error steps).
- Test half of PB is not touched.

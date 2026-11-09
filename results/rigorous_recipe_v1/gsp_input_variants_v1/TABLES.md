# GSP input variants on frozen C4.U (development data)

Source: `RESULTS.json` (this dir), produced by `run.py`; parity in `PARITY.json`.
All variants call `frozen_c4u/c4u.py:c4u` unchanged; only the input columns and the absolute-vote map differ.
Counts (flags, errors, no-flag share, step error rate) are over the steps the benchmark labels, on the evaluated answers.
CIs: paired bootstrap of (variant - R1), 2000 draws over source groups, fits held fixed (`E.boot_weights`).

## What each arm is

- **R1** = frozen C4.U: [zp (answer-z of the PRM risk arm), p standardized over the cell, 16 channels as answer-z of the global rank->normal]; col 0 GAP vote, col 1 votes p > .5. Parity with `c4u_external_v1/FIXED.json` C4.U: 12/12 cells, PRMScore / within-AUC / prevalence diff < 1e-9, flag hash equal (`PARITY.json`, 180 checks, max diff 1.4e-14).
- **V1** (gsp-v1-prm-raw-once): zp dropped; the PRM enters once as p = 1 - reward, standardized over the cell (one affine map for all steps, so no within-answer normalization). It is column 0 (the L-SML anchor, never re-oriented) and votes p > .5. Reason: p > .5 is the recipe's own rule for the raw PRM column; the GAP vote is a within-answer rule, which is what V1 removes. Telemetry as R1.
- **V1g** (diagnostic only): V1 with the GAP vote on column 0, to separate the vote choice from the input change.
- **V2** (gsp-v2-tele-raw): the 16 channels enter as raw values with one global standardization per channel over the cell (affine; digit channels over their active steps, inactive steps set to 0, the same neutral fill R1 uses; 45-315 inactive steps on PRMBench, 0 on Socratic/Hard2Verify; no non-finite values). No rank->normal, no answer-z. PRM columns as R1.
- **V1+V2**: both.
- Votes everywhere follow the frozen code: GAP votes on telemetry after orientation; the GAP rule z-scores within the answer internally, so the vote itself is unchanged by any per-answer affine map; V2 changes the votes only through dropping the rank->normal map.
- Earlier, different tests: stage-1 R2 centered within answer + one global SD (not raw); R3 one PRM view but a centered logit (still within-answer); Step 493 (`results/raw17_only_v1`) used raw logit PRM plus rank->normal channels with global top-B votes and the old count. V1 here keeps everything of C4.U and drops only zp; V2 drops the rank->normal as well as answer-z.
- PRM+GAP picks the better of two PRM scales with labels on the evaluated answers (as in FIXED.json). Oct 22 fusion = stored CHAIN_N16 + GAP (PRMBench only; `email_2026-11-08/NUMBERS.json`).
- No RecipeFailure in any of 60 fits. Label switches without failure: V1 on PRMBench Qwen-72B (prevalence .774, within-AUC .174) and the frozen R1 itself on Hard2Verify RLHFlow (prevalence .850); V2 keeps that switch (.793).

## prmbench (PRMScore)

| arm | PRM | official, own count | minus R1 | official, GAP count | minus R1 (GAP) | within-AUC | minus R1 | mean flags / true errors | no-flag share / error-free share | est. prevalence / true step error rate | groups | group holding column 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 = C4.U (frozen) | qwen_prm_7b | 71.44 | - | 71.20 | - | 0.8398 | - | 2.50 / 2.12 | 0.003 / 0.028 | 0.181 / 0.158 | 5 | zp, p |
| R1 = C4.U (frozen) | qwen_prm_72b | 72.58 | - | 72.50 | - | 0.8527 | - | 2.48 / 2.12 | 0.000 / 0.028 | 0.181 / 0.158 | 6 | zp, p |
| R1 = C4.U (frozen) | pure_prm | 69.94 | - | 69.67 | - | 0.8181 | - | 2.28 / 2.12 | 0.001 / 0.028 | 0.167 / 0.158 | 5 | zp, p |
| R1 = C4.U (frozen) | rlhflow_prm | 67.88 | - | 67.43 | - | 0.7900 | - | 2.10 / 2.12 | 0.001 / 0.028 | 0.152 / 0.158 | 5 | zp, p |
| V1 PRM once, raw p | qwen_prm_7b | 69.66 | -1.78 [-2.06, -1.51] | 69.70 | -1.51 [-1.88, -1.13] | 0.8206 | -0.0192 [-0.0216, -0.0170] | 2.36 / 2.12 | 0.016 / 0.028 | 0.190 / 0.158 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1 PRM once, raw p | qwen_prm_72b | 18.76 | -53.82 [-54.65, -53.01] | 42.30 | -30.20 [-31.16, -29.27] | 0.1740 | -0.6787 [-0.6910, -0.6663] | 10.40 / 2.12 | 0.000 / 0.028 | 0.774 / 0.158 | 5 | p, energy_innovation, top15_turnover, top50_js |
| V1 PRM once, raw p | pure_prm | 68.02 | -1.92 [-2.19, -1.63] | 68.25 | -1.42 [-1.79, -1.07] | 0.7886 | -0.0295 [-0.0321, -0.0268] | 2.32 / 2.12 | 0.000 / 0.028 | 0.173 / 0.158 | 4 | p, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0 |
| V1 PRM once, raw p | rlhflow_prm | 67.44 | -0.44 [-0.75, -0.13] | 66.88 | -0.55 [-0.90, -0.19] | 0.7826 | -0.0074 [-0.0099, -0.0050] | 1.56 / 2.12 | 0.018 / 0.028 | 0.113 / 0.158 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, bocpd_p0 |
| V2 raw telemetry | qwen_prm_7b | 71.14 | -0.29 [-0.56, -0.01] | 70.73 | -0.48 [-0.80, -0.15] | 0.8361 | -0.0037 [-0.0053, -0.0021] | 2.56 / 2.12 | 0.002 / 0.028 | 0.184 / 0.158 | 8 | zp, p |
| V2 raw telemetry | qwen_prm_72b | 72.26 | -0.32 [-0.60, -0.04] | 72.18 | -0.32 [-0.59, -0.04] | 0.8496 | -0.0031 [-0.0047, -0.0015] | 2.47 / 2.12 | 0.002 / 0.028 | 0.178 / 0.158 | 6 | zp, p |
| V2 raw telemetry | pure_prm | 69.54 | -0.41 [-0.70, -0.10] | 69.58 | -0.10 [-0.40, +0.20] | 0.8183 | +0.0002 [-0.0013, +0.0017] | 2.37 / 2.12 | 0.001 / 0.028 | 0.175 / 0.158 | 5 | zp, p |
| V2 raw telemetry | rlhflow_prm | 67.72 | -0.16 [-0.47, +0.16] | 67.22 | -0.21 [-0.55, +0.13] | 0.7866 | -0.0034 [-0.0054, -0.0012] | 1.99 / 2.12 | 0.004 / 0.028 | 0.145 / 0.158 | 5 | zp, p |
| V1+V2 | qwen_prm_7b | 71.22 | -0.22 [-0.49, +0.06] | 70.91 | -0.29 [-0.62, +0.04] | 0.8347 | -0.0052 [-0.0070, -0.0034] | 2.60 / 2.12 | 0.002 / 0.028 | 0.187 / 0.158 | 8 | p |
| V1+V2 | qwen_prm_72b | 71.59 | -0.99 [-1.30, -0.68] | 71.83 | -0.66 [-0.99, -0.33] | 0.8479 | -0.0047 [-0.0066, -0.0029] | 2.74 / 2.12 | 0.001 / 0.028 | 0.196 / 0.158 | 8 | p |
| V1+V2 | pure_prm | 66.58 | -3.36 [-3.73, -2.96] | 68.39 | -1.28 [-1.67, -0.91] | 0.7926 | -0.0255 [-0.0281, -0.0227] | 2.74 / 2.12 | 0.002 / 0.028 | 0.203 / 0.158 | 4 | p, chosen_surprisal, true_tail50, energy_level, realized_z, realized_drv |
| V1+V2 | rlhflow_prm | 67.06 | -0.82 [-1.18, -0.45] | 66.97 | -0.46 [-0.90, -0.01] | 0.7790 | -0.0110 [-0.0140, -0.0079] | 1.68 / 2.12 | 0.006 / 0.028 | 0.123 / 0.158 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_7b | 69.66 | -1.78 [-2.06, -1.51] | 69.70 | -1.51 [-1.88, -1.13] | 0.8206 | -0.0192 [-0.0216, -0.0170] | 2.36 / 2.12 | 0.016 / 0.028 | 0.190 / 0.158 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_72b | 69.04 | -3.54 [-3.87, -3.21] | 70.28 | -2.21 [-2.61, -1.79] | 0.8259 | -0.0268 [-0.0295, -0.0241] | 3.06 / 2.12 | 0.000 / 0.028 | 0.229 / 0.158 | 5 | p, energy_innovation, top15_turnover, top50_js |
| V1g (diagnostic: V1, GAP vote on p) | pure_prm | 68.02 | -1.92 [-2.19, -1.64] | 68.25 | -1.42 [-1.79, -1.07] | 0.7885 | -0.0296 [-0.0322, -0.0269] | 2.31 / 2.12 | 0.000 / 0.028 | 0.172 / 0.158 | 4 | p, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0 |
| V1g (diagnostic: V1, GAP vote on p) | rlhflow_prm | 67.54 | -0.34 [-0.66, -0.02] | 66.88 | -0.54 [-0.89, -0.17] | 0.7824 | -0.0076 [-0.0101, -0.0052] | 1.58 / 2.12 | 0.015 / 0.028 | 0.115 / 0.158 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, bocpd_p0 |

Reference rows (not refitted here; FIXED.json / NUMBERS.json):

| row | PRM | official | within-AUC | mean flags / true errors | no-flag share / error-free share |
|---|---|---|---|---|---|
| PRM+GAP | qwen_prm_7b | 68.01 | 0.8012 | 1.77 / 2.12 | 0.000 / 0.028 |
| PRM native | qwen_prm_7b | 65.49 | 0.8012 | - | - |
| AUTO+GAP | qwen_prm_7b | 69.87 | 0.8243 | - | - |
| Oct22 fusion (CHAIN_N16+GAP) | qwen_prm_7b | 70.40 | 0.8377 | - | - |
| PRM+GAP | qwen_prm_72b | 69.49 | 0.7948 | 1.87 / 2.12 | 0.000 / 0.028 |
| PRM native | qwen_prm_72b | 68.18 | 0.7948 | - | - |
| AUTO+GAP | qwen_prm_72b | 70.18 | 0.8278 | - | - |
| Oct22 fusion (CHAIN_N16+GAP) | qwen_prm_72b | 71.09 | 0.8428 | - | - |
| PRM+GAP | pure_prm | 66.24 | 0.7628 | 2.24 / 2.12 | 0.000 / 0.028 |
| PRM native | pure_prm | 65.31 | 0.7628 | - | - |
| AUTO+GAP | pure_prm | 69.06 | 0.7990 | - | - |
| Oct22 fusion (CHAIN_N16+GAP) | pure_prm | 69.51 | 0.8156 | - | - |
| PRM+GAP | rlhflow_prm | 59.39 | 0.6624 | 2.15 / 2.12 | 0.000 / 0.028 |
| PRM native | rlhflow_prm | 54.43 | 0.6624 | - | - |
| AUTO+GAP | rlhflow_prm | 65.92 | 0.7647 | - | - |
| Oct22 fusion (CHAIN_N16+GAP) | rlhflow_prm | 66.25 | 0.7749 | - | - |

Each arm minus PRM+GAP (official, own count; paired bootstrap, fits fixed):

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| R1 = C4.U (frozen) | +3.43 [+2.98, +3.89] | +3.08 [+2.62, +3.53] | +3.71 [+3.22, +4.18] | +8.49 [+7.84, +9.16] |
| V1 PRM once, raw p | +1.65 [+1.10, +2.20] | -50.74 [-51.59, -49.87] | +1.78 [+1.23, +2.34] | +8.05 [+7.36, +8.76] |
| V2 raw telemetry | +3.14 [+2.66, +3.61] | +2.76 [+2.28, +3.24] | +3.30 [+2.76, +3.83] | +8.33 [+7.70, +8.99] |
| V1+V2 | +3.21 [+2.73, +3.68] | +2.09 [+1.61, +2.61] | +0.35 [-0.26, +0.95] | +7.67 [+6.99, +8.39] |
| V1g (diagnostic: V1, GAP vote on p) | +1.65 [+1.10, +2.20] | -0.45 [-1.02, +0.11] | +1.78 [+1.24, +2.33] | +8.15 [+7.46, +8.85] |

## socratic (PRMScore)

| arm | PRM | official, own count | minus R1 | official, GAP count | minus R1 (GAP) | within-AUC | minus R1 | mean flags / true errors | no-flag share / error-free share | est. prevalence / true step error rate | groups | group holding column 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 = C4.U (frozen) | qwen_prm_7b | 72.49 | - | 71.00 | - | 0.8258 | - | 2.75 / 2.98 | 0.000 / 0.002 | 0.316 / 0.343 | 4 | zp, p |
| R1 = C4.U (frozen) | qwen_prm_72b | 67.25 | - | 68.74 | - | 0.8117 | - | 1.60 / 2.98 | 0.037 / 0.002 | 0.186 / 0.343 | 4 | zp, p |
| R1 = C4.U (frozen) | pure_prm | 66.52 | - | 67.76 | - | 0.7333 | - | 1.87 / 2.98 | 0.013 / 0.002 | 0.218 / 0.343 | 5 | zp, p |
| R1 = C4.U (frozen) | rlhflow_prm | 53.87 | - | 58.33 | - | 0.5955 | - | 1.11 / 2.98 | 0.167 / 0.002 | 0.123 / 0.343 | 5 | zp, p |
| V1 PRM once, raw p | qwen_prm_7b | 66.85 | -5.64 [-6.22, -5.05] | 67.63 | -3.37 [-3.99, -2.76] | 0.7546 | -0.0712 [-0.0766, -0.0662] | 2.14 / 2.98 | 0.002 / 0.002 | 0.248 / 0.343 | 5 | p, q15_H1, chosen_surprisal, logprob_margin, true_tail50 |
| V1 PRM once, raw p | qwen_prm_72b | 51.07 | -16.18 [-17.04, -15.38] | 52.71 | -16.03 [-16.91, -15.22] | 0.5533 | -0.2584 [-0.2696, -0.2482] | 1.61 / 2.98 | 0.053 / 0.002 | 0.151 / 0.343 | 4 | p, energy_innovation, top15_turnover, top50_js, dominant_freq16 |
| V1 PRM once, raw p | pure_prm | 63.00 | -3.53 [-3.98, -3.08] | 63.75 | -4.01 [-4.46, -3.57] | 0.6725 | -0.0608 [-0.0648, -0.0569] | 1.90 / 2.98 | 0.009 / 0.002 | 0.216 / 0.343 | 5 | p, energy_innovation, top15_turnover, top50_js |
| V1 PRM once, raw p | rlhflow_prm | 53.36 | -0.51 [-0.73, -0.31] | 58.47 | +0.14 [-0.00, +0.28] | 0.5974 | +0.0019 [+0.0011, +0.0027] | 1.01 / 2.98 | 0.193 / 0.002 | 0.117 / 0.343 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V2 raw telemetry | qwen_prm_7b | 69.89 | -2.59 [-3.13, -2.02] | 69.12 | -1.87 [-2.45, -1.31] | 0.7984 | -0.0274 [-0.0311, -0.0237] | 2.31 / 2.98 | 0.003 / 0.002 | 0.266 / 0.343 | 5 | zp, p, q15_H1, true_tail50 |
| V2 raw telemetry | qwen_prm_72b | 60.21 | -7.04 [-7.79, -6.34] | 60.15 | -8.59 [-9.34, -7.85] | 0.6631 | -0.1485 [-0.1573, -0.1403] | 2.05 / 2.98 | 0.000 / 0.002 | 0.236 / 0.343 | 6 | zp, p |
| V2 raw telemetry | pure_prm | 65.80 | -0.72 [-1.16, -0.29] | 66.86 | -0.90 [-1.26, -0.52] | 0.7092 | -0.0241 [-0.0271, -0.0213] | 2.04 / 2.98 | 0.005 / 0.002 | 0.237 / 0.343 | 5 | zp, p, energy_level |
| V2 raw telemetry | rlhflow_prm | 56.38 | +2.50 [+1.88, +3.14] | 56.27 | -2.06 [-2.49, -1.60] | 0.5890 | -0.0065 [-0.0091, -0.0037] | 2.66 / 2.98 | 0.004 / 0.002 | 0.366 / 0.343 | 5 | zp, p |
| V1+V2 | qwen_prm_7b | 61.90 | -10.59 [-11.28, -9.90] | 62.94 | -8.06 [-8.77, -7.38] | 0.7077 | -0.1181 [-0.1252, -0.1117] | 1.78 / 2.98 | 0.016 / 0.002 | 0.205 / 0.343 | 5 | p, q15_H1, chosen_surprisal, true_tail50 |
| V1+V2 | qwen_prm_72b | 55.58 | -11.67 [-12.46, -10.93] | 57.50 | -11.24 [-12.02, -10.46] | 0.6182 | -0.1934 [-0.2032, -0.1843] | 1.61 / 2.98 | 0.014 / 0.002 | 0.183 / 0.343 | 5 | p, top15_turnover, top50_js, dominant_freq16 |
| V1+V2 | pure_prm | 65.61 | -0.91 [-1.33, -0.48] | 67.16 | -0.60 [-0.93, -0.24] | 0.7121 | -0.0213 [-0.0245, -0.0183] | 2.00 / 2.98 | 0.009 / 0.002 | 0.230 / 0.343 | 6 | p, energy_level |
| V1+V2 | rlhflow_prm | 56.31 | +2.44 [+1.82, +3.08] | 56.08 | -2.25 [-2.69, -1.78] | 0.5872 | -0.0084 [-0.0111, -0.0056] | 2.65 / 2.98 | 0.004 / 0.002 | 0.239 / 0.343 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_7b | 66.86 | -5.63 [-6.21, -5.02] | 67.65 | -3.35 [-3.97, -2.74] | 0.7542 | -0.0716 [-0.0771, -0.0666] | 2.17 / 2.98 | 0.001 / 0.002 | 0.250 / 0.343 | 5 | p, q15_H1, chosen_surprisal, logprob_margin, true_tail50 |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_72b | 51.08 | -16.17 [-17.04, -15.35] | 52.71 | -16.03 [-16.91, -15.22] | 0.5532 | -0.2585 [-0.2697, -0.2484] | 1.62 / 2.98 | 0.053 / 0.002 | 0.152 / 0.343 | 4 | p, energy_innovation, top15_turnover, top50_js, dominant_freq16 |
| V1g (diagnostic: V1, GAP vote on p) | pure_prm | 63.00 | -3.53 [-3.98, -3.08] | 63.75 | -4.01 [-4.46, -3.57] | 0.6725 | -0.0608 [-0.0648, -0.0569] | 1.90 / 2.98 | 0.009 / 0.002 | 0.216 / 0.343 | 5 | p, energy_innovation, top15_turnover, top50_js |
| V1g (diagnostic: V1, GAP vote on p) | rlhflow_prm | 53.36 | -0.51 [-0.73, -0.31] | 58.47 | +0.14 [-0.00, +0.28] | 0.5974 | +0.0019 [+0.0011, +0.0027] | 1.01 / 2.98 | 0.193 / 0.002 | 0.117 / 0.343 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |

Reference rows (not refitted here; FIXED.json / NUMBERS.json):

| row | PRM | official | within-AUC | mean flags / true errors | no-flag share / error-free share |
|---|---|---|---|---|---|
| PRM+GAP | qwen_prm_7b | 70.10 | 0.8236 | 2.10 / 2.98 | 0.000 / 0.002 |
| PRM native | qwen_prm_7b | 68.09 | 0.8236 | - | - |
| AUTO+GAP | qwen_prm_7b | 65.48 | 0.7220 | - | - |
| PRM+GAP | qwen_prm_72b | 71.72 | 0.8141 | 2.35 / 2.98 | 0.000 / 0.002 |
| PRM native | qwen_prm_72b | 71.96 | 0.8141 | - | - |
| AUTO+GAP | qwen_prm_72b | 60.41 | 0.6612 | - | - |
| PRM+GAP | pure_prm | 70.59 | 0.7956 | 3.01 / 2.98 | 0.000 / 0.002 |
| PRM native | pure_prm | 63.71 | 0.7956 | - | - |
| AUTO+GAP | pure_prm | 63.45 | 0.6600 | - | - |
| PRM+GAP | rlhflow_prm | 50.38 | 0.5494 | 1.83 / 2.98 | 0.000 / 0.002 |
| PRM native | rlhflow_prm | 48.12 | 0.5494 | - | - |
| AUTO+GAP | rlhflow_prm | 57.66 | 0.5953 | - | - |

Each arm minus PRM+GAP (official, own count; paired bootstrap, fits fixed):

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| R1 = C4.U (frozen) | +2.39 [+1.84, +2.94] | -4.48 [-5.12, -3.82] | -4.06 [-4.88, -3.24] | +3.49 [+2.59, +4.42] |
| V1 PRM once, raw p | -3.25 [-4.01, -2.46] | -20.66 [-21.75, -19.68] | -7.59 [-8.52, -6.69] | +2.98 [+2.07, +3.92] |
| V2 raw telemetry | -0.20 [-0.94, +0.49] | -11.52 [-12.45, -10.64] | -4.79 [-5.72, -3.89] | +5.99 [+5.01, +7.00] |
| V1+V2 | -8.20 [-9.04, -7.40] | -16.14 [-17.14, -15.21] | -4.97 [-5.91, -4.08] | +5.93 [+4.95, +6.93] |
| V1g (diagnostic: V1, GAP vote on p) | -3.24 [-4.02, -2.48] | -20.64 [-21.73, -19.67] | -7.59 [-8.52, -6.69] | +2.98 [+2.07, +3.92] |

## hard2verify (Balanced F1)

| arm | PRM | official, own count | minus R1 | official, GAP count | minus R1 (GAP) | within-AUC | minus R1 | mean flags / true errors | no-flag share / error-free share | est. prevalence / true step error rate | groups | group holding column 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 = C4.U (frozen) | qwen_prm_7b | 37.79 | - | 47.38 | - | 0.6099 | - | 1.69 / 3.86 | 0.011 / 0.232 | 0.176 / 0.401 | 5 | zp, p |
| R1 = C4.U (frozen) | qwen_prm_72b | 34.61 | - | 42.66 | - | 0.5587 | - | 1.65 / 3.86 | 0.000 / 0.232 | 0.177 / 0.401 | 4 | zp, p |
| R1 = C4.U (frozen) | pure_prm | 35.96 | - | 43.03 | - | 0.5022 | - | 1.89 / 3.86 | 0.006 / 0.232 | 0.201 / 0.401 | 5 | zp, p |
| R1 = C4.U (frozen) | rlhflow_prm | 21.96 | - | 35.59 | - | 0.4779 | - | 8.24 / 3.86 | 0.000 / 0.232 | 0.850 / 0.401 | 5 | zp, p |
| V1 PRM once, raw p | qwen_prm_7b | 33.98 | -3.81 [-5.63, -1.88] | 46.94 | -0.44 [-3.41, +2.42] | 0.5939 | -0.0160 [-0.0265, -0.0062] | 1.53 / 3.86 | 0.017 / 0.232 | 0.157 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1 PRM once, raw p | qwen_prm_72b | 39.67 | +5.07 [+2.39, +7.58] | 45.75 | +3.09 [-0.23, +6.70] | 0.5770 | +0.0183 [-0.0024, +0.0381] | 1.98 / 3.86 | 0.000 / 0.232 | 0.206 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50 |
| V1 PRM once, raw p | pure_prm | 34.21 | -1.75 [-3.04, -0.63] | 40.72 | -2.31 [-5.16, +0.49] | 0.4917 | -0.0105 [-0.0166, -0.0041] | 1.79 / 3.86 | 0.011 / 0.232 | 0.192 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, energy_innovation |
| V1 PRM once, raw p | rlhflow_prm | 27.58 | +5.62 [+0.25, +10.93] | 37.66 | +2.07 [-2.89, +7.13] | 0.4949 | +0.0170 [-0.0674, +0.0963] | 1.40 / 3.86 | 0.051 / 0.232 | 0.152 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V2 raw telemetry | qwen_prm_7b | 51.52 | +13.73 [+11.40, +16.10] | 49.53 | +2.15 [-1.37, +5.67] | 0.6518 | +0.0419 [+0.0274, +0.0576] | 2.72 / 3.86 | 0.006 / 0.232 | 0.294 / 0.401 | 5 | zp, p |
| V2 raw telemetry | qwen_prm_72b | 44.59 | +9.98 [+7.37, +12.76] | 43.84 | +1.18 [-1.91, +3.93] | 0.5636 | +0.0049 [-0.0081, +0.0196] | 2.40 / 3.86 | 0.000 / 0.232 | 0.245 / 0.401 | 6 | zp, p |
| V2 raw telemetry | pure_prm | 43.74 | +7.78 [+5.50, +10.22] | 36.39 | -6.65 [-10.72, -2.53] | 0.4728 | -0.0294 [-0.0433, -0.0175] | 2.85 / 3.86 | 0.000 / 0.232 | 0.298 / 0.401 | 6 | zp, p |
| V2 raw telemetry | rlhflow_prm | 29.66 | +7.70 [+5.78, +9.83] | 34.26 | -1.33 [-4.22, +1.32] | 0.4579 | -0.0201 [-0.0352, -0.0058] | 7.63 / 3.86 | 0.000 / 0.232 | 0.793 / 0.401 | 5 | zp, p |
| V1+V2 | qwen_prm_7b | 48.44 | +10.65 [+8.11, +13.38] | 51.88 | +4.50 [+1.28, +7.71] | 0.6455 | +0.0356 [+0.0205, +0.0515] | 2.43 / 3.86 | 0.011 / 0.232 | 0.269 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1+V2 | qwen_prm_72b | 43.37 | +8.76 [+5.67, +11.50] | 44.14 | +1.49 [-2.82, +5.61] | 0.5735 | +0.0148 [-0.0062, +0.0370] | 2.36 / 3.86 | 0.006 / 0.232 | 0.245 / 0.401 | 5 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, bocpd_p0 |
| V1+V2 | pure_prm | 43.55 | +7.59 [+5.30, +10.02] | 35.92 | -7.12 [-11.15, -3.11] | 0.4696 | -0.0326 [-0.0461, -0.0207] | 2.81 / 3.86 | 0.000 / 0.232 | 0.295 / 0.401 | 5 | p, q15_H1, q15_VE1, logprob_margin, bocpd_p0 |
| V1+V2 | rlhflow_prm | 35.48 | +13.52 [+8.78, +18.35] | 36.98 | +1.38 [-4.54, +7.01] | 0.4830 | +0.0051 [-0.0787, +0.0852] | 2.07 / 3.86 | 0.000 / 0.232 | 0.216 / 0.401 | 5 | p, q15_H1, q15_VE1, true_tail50, energy_level |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_7b | 33.98 | -3.81 [-5.63, -1.88] | 46.94 | -0.44 [-3.41, +2.42] | 0.5939 | -0.0160 [-0.0265, -0.0062] | 1.53 / 3.86 | 0.017 / 0.232 | 0.157 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |
| V1g (diagnostic: V1, GAP vote on p) | qwen_prm_72b | 39.47 | +4.86 [+2.40, +7.27] | 45.77 | +3.11 [-0.25, +6.73] | 0.5803 | +0.0216 [+0.0017, +0.0407] | 1.99 / 3.86 | 0.000 / 0.232 | 0.208 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50 |
| V1g (diagnostic: V1, GAP vote on p) | pure_prm | 34.19 | -1.77 [-3.05, -0.64] | 40.72 | -2.31 [-5.16, +0.49] | 0.4920 | -0.0102 [-0.0162, -0.0038] | 1.80 / 3.86 | 0.011 / 0.232 | 0.193 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, energy_innovation |
| V1g (diagnostic: V1, GAP vote on p) | rlhflow_prm | 27.58 | +5.62 [+0.25, +10.93] | 37.66 | +2.07 [-2.89, +7.13] | 0.4949 | +0.0170 [-0.0674, +0.0963] | 1.40 / 3.86 | 0.051 / 0.232 | 0.152 / 0.401 | 4 | p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level |

Reference rows (not refitted here; FIXED.json / NUMBERS.json):

| row | PRM | official | within-AUC | mean flags / true errors | no-flag share / error-free share |
|---|---|---|---|---|---|
| PRM+GAP | qwen_prm_7b | 45.82 | 0.6376 | 2.32 / 3.86 | 0.000 / 0.232 |
| PRM native | qwen_prm_7b | 16.33 | 0.6376 | - | - |
| AUTO+GAP | qwen_prm_7b | 45.59 | 0.5696 | - | - |
| PRM+GAP | qwen_prm_72b | 35.52 | 0.5127 | 2.05 / 3.86 | 0.000 / 0.232 |
| PRM native | qwen_prm_72b | 31.14 | 0.5127 | - | - |
| AUTO+GAP | qwen_prm_72b | 46.03 | 0.5627 | - | - |
| PRM+GAP | pure_prm | 50.76 | 0.7631 | 2.55 / 3.86 | 0.000 / 0.232 |
| PRM native | pure_prm | 52.59 | 0.7631 | - | - |
| AUTO+GAP | pure_prm | 38.70 | 0.4707 | - | - |
| PRM+GAP | rlhflow_prm | 5.11 | 0.1846 | 1.05 / 3.86 | 0.000 / 0.232 |
| PRM native | rlhflow_prm | 5.93 | 0.1846 | - | - |
| AUTO+GAP | rlhflow_prm | 35.49 | 0.4860 | - | - |

Each arm minus PRM+GAP (official, own count; paired bootstrap, fits fixed):

| arm | qwen_prm_7b | qwen_prm_72b | pure_prm | rlhflow_prm |
|---|---|---|---|---|
| R1 = C4.U (frozen) | -8.03 [-12.75, -3.29] | -0.91 [-4.72, +2.87] | -14.80 [-20.86, -9.63] | +16.85 [+13.68, +20.22] |
| V1 PRM once, raw p | -11.84 [-16.62, -6.82] | +4.16 [-0.27, +8.41] | -16.55 [-22.81, -11.28] | +22.47 [+18.41, +26.83] |
| V2 raw telemetry | +5.70 [+0.88, +10.29] | +9.07 [+5.57, +12.54] | -7.01 [-12.68, -2.01] | +24.55 [+21.19, +27.92] |
| V1+V2 | +2.62 [-2.41, +7.24] | +7.85 [+3.81, +11.71] | -7.21 [-13.01, -2.17] | +30.37 [+26.67, +34.19] |
| V1g (diagnostic: V1, GAP vote on p) | -11.84 [-16.62, -6.82] | +3.95 [-0.51, +8.22] | -16.56 [-22.85, -11.29] | +22.47 [+18.41, +26.83] |

## Groups per arm (column names; first listed group order as fitted)

- prmbench|qwen_prm_7b R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {zp, p}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {chosen_surprisal, realized_z, realized_drv}
- prmbench|qwen_prm_7b V1: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|qwen_prm_7b V2: K=8, unassigned 0; {q15_VE1, logprob_margin, energy_level}; {q15_H1, chosen_surprisal, true_tail50}; {energy_innovation, top15_turnover, top50_js}; {bocpd_p0}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}; {dominant_freq16}; {realized_z, realized_drv}
- prmbench|qwen_prm_7b V1V2: K=8, unassigned 0; {energy_innovation, top15_turnover, top50_js}; {q15_VE1, logprob_margin, energy_level}; {dominant_freq16}; {bocpd_p0}; {p}; {digit_alternative, digit_spread, digit_alternative_innovation}; {realized_z, realized_drv}; {q15_H1, chosen_surprisal, true_tail50}
- prmbench|qwen_prm_7b V1g: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|qwen_prm_72b R1: K=6, unassigned 0; {digit_alternative, digit_spread, digit_alternative_innovation}; {realized_z, realized_drv}; {zp, p}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level}; {dominant_freq16, bocpd_p0}; {energy_innovation, top15_turnover, top50_js}
- prmbench|qwen_prm_72b V1: K=5, unassigned 0; {dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level}; {p, energy_innovation, top15_turnover, top50_js}; {realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|qwen_prm_72b V2: K=6, unassigned 0; {energy_level, dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50}; {energy_innovation, top15_turnover, top50_js}; {zp, p}; {realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|qwen_prm_72b V1V2: K=8, unassigned 0; {q15_H1, chosen_surprisal, true_tail50}; {digit_alternative, digit_spread, digit_alternative_innovation}; {realized_z, realized_drv}; {q15_VE1, logprob_margin, energy_level}; {bocpd_p0}; {p}; {dominant_freq16}; {energy_innovation, top15_turnover, top50_js}
- prmbench|qwen_prm_72b V1g: K=5, unassigned 0; {dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, energy_level}; {p, energy_innovation, top15_turnover, top50_js}; {realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|pure_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {zp, p}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {chosen_surprisal, realized_z, realized_drv}
- prmbench|pure_prm V1: K=4, unassigned 0; {p, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|pure_prm V2: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin}; {digit_alternative, digit_spread, digit_alternative_innovation}; {chosen_surprisal, true_tail50, energy_level, realized_z, realized_drv}; {zp, p}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}
- prmbench|pure_prm V1V2: K=4, unassigned 0; {q15_H1, q15_VE1, logprob_margin}; {p, chosen_surprisal, true_tail50, energy_level, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}
- prmbench|pure_prm V1g: K=4, unassigned 0; {p, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|rlhflow_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {energy_innovation, top15_turnover, top50_js, dominant_freq16}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|rlhflow_prm V1: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|rlhflow_prm V2: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- prmbench|rlhflow_prm V1V2: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- prmbench|rlhflow_prm V1g: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|qwen_prm_7b R1: K=4, unassigned 0; {q15_VE1, energy_level, digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}; {true_tail50, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {q15_H1, chosen_surprisal, logprob_margin, realized_z, realized_drv}
- socratic|qwen_prm_7b V1: K=5, unassigned 0; {q15_VE1, energy_level, dominant_freq16}; {p, q15_H1, chosen_surprisal, logprob_margin, true_tail50}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_innovation, top15_turnover, top50_js, bocpd_p0}; {realized_z, realized_drv}
- socratic|qwen_prm_7b V2: K=5, unassigned 0; {q15_VE1, energy_level, top15_turnover, top50_js, dominant_freq16}; {energy_innovation, bocpd_p0}; {zp, p, q15_H1, true_tail50}; {digit_alternative, digit_spread, digit_alternative_innovation}; {chosen_surprisal, logprob_margin, realized_z, realized_drv}
- socratic|qwen_prm_7b V1V2: K=5, unassigned 0; {digit_alternative, digit_spread, digit_alternative_innovation}; {p, q15_H1, chosen_surprisal, true_tail50}; {q15_VE1, energy_level, top15_turnover, top50_js, dominant_freq16}; {logprob_margin, realized_z, realized_drv}; {energy_innovation, bocpd_p0}
- socratic|qwen_prm_7b V1g: K=5, unassigned 0; {q15_VE1, energy_level, dominant_freq16}; {p, q15_H1, chosen_surprisal, logprob_margin, true_tail50}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_innovation, top15_turnover, top50_js, bocpd_p0}; {realized_z, realized_drv}
- socratic|qwen_prm_72b R1: K=4, unassigned 0; {energy_level, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, realized_z, realized_drv}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|qwen_prm_72b V1: K=4, unassigned 0; {p, energy_innovation, top15_turnover, top50_js, dominant_freq16}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, realized_drv}; {energy_level, bocpd_p0, realized_z}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|qwen_prm_72b V2: K=6, unassigned 0; {digit_alternative, digit_spread, digit_alternative_innovation}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, realized_drv}; {top15_turnover, top50_js, dominant_freq16}; {energy_level, energy_innovation, bocpd_p0}; {zp, p}; {realized_z}
- socratic|qwen_prm_72b V1V2: K=5, unassigned 0; {p, top15_turnover, top50_js, dominant_freq16}; {q15_H1, chosen_surprisal, logprob_margin, true_tail50, realized_drv}; {energy_level, energy_innovation, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {q15_VE1, realized_z}
- socratic|qwen_prm_72b V1g: K=4, unassigned 0; {p, energy_innovation, top15_turnover, top50_js, dominant_freq16}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, realized_drv}; {energy_level, bocpd_p0, realized_z}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|pure_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- socratic|pure_prm V1: K=5, unassigned 0; {p, energy_innovation, top15_turnover, top50_js}; {chosen_surprisal, realized_z, realized_drv}; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {digit_alternative, digit_spread, digit_alternative_innovation}; {dominant_freq16, bocpd_p0}
- socratic|pure_prm V2: K=5, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16}; {zp, p, energy_level}; {chosen_surprisal, true_tail50, bocpd_p0, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {q15_H1, q15_VE1, logprob_margin}
- socratic|pure_prm V1V2: K=6, unassigned 0; {top15_turnover, top50_js}; {q15_H1, q15_VE1, logprob_margin, true_tail50}; {p, energy_level}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_innovation, dominant_freq16, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}
- socratic|pure_prm V1g: K=5, unassigned 0; {p, energy_innovation, top15_turnover, top50_js}; {chosen_surprisal, realized_z, realized_drv}; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {digit_alternative, digit_spread, digit_alternative_innovation}; {dominant_freq16, bocpd_p0}
- socratic|rlhflow_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- socratic|rlhflow_prm V1: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|rlhflow_prm V2: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {zp, p}; {chosen_surprisal, realized_z, realized_drv}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|rlhflow_prm V1V2: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- socratic|rlhflow_prm V1g: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_7b R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {zp, p}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_7b V1: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_7b V2: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, energy_innovation, realized_z, realized_drv}; {top15_turnover, top50_js, dominant_freq16}; {bocpd_p0, digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- hard2verify|qwen_prm_7b V1V2: K=4, unassigned 0; {top15_turnover, top50_js, dominant_freq16}; {chosen_surprisal, energy_innovation, realized_z, realized_drv}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {bocpd_p0, digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_7b V1g: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_72b R1: K=4, unassigned 0; {energy_level, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {q15_H1, q15_VE1, chosen_surprisal, logprob_margin, true_tail50, realized_z, realized_drv}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_72b V1: K=4, unassigned 0; {energy_level, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|qwen_prm_72b V2: K=6, unassigned 0; {energy_level, energy_innovation, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {top15_turnover, top50_js, dominant_freq16}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}; {q15_H1, q15_VE1, logprob_margin, true_tail50}
- hard2verify|qwen_prm_72b V1V2: K=5, unassigned 0; {top15_turnover, top50_js, dominant_freq16}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_level, energy_innovation}
- hard2verify|qwen_prm_72b V1g: K=4, unassigned 0; {energy_level, energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|pure_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, energy_innovation}; {top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- hard2verify|pure_prm V1: K=4, unassigned 0; {top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, energy_innovation}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|pure_prm V2: K=6, unassigned 0; {true_tail50, energy_level, energy_innovation}; {chosen_surprisal, realized_z, realized_drv}; {top15_turnover, top50_js, dominant_freq16}; {zp, p}; {digit_alternative, digit_spread, digit_alternative_innovation}; {q15_H1, q15_VE1, logprob_margin, bocpd_p0}
- hard2verify|pure_prm V1V2: K=5, unassigned 0; {top15_turnover, top50_js, dominant_freq16}; {p, q15_H1, q15_VE1, logprob_margin, bocpd_p0}; {true_tail50, energy_level, energy_innovation}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|pure_prm V1g: K=4, unassigned 0; {top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level, energy_innovation}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|rlhflow_prm R1: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}; {zp, p}
- hard2verify|rlhflow_prm V1: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}
- hard2verify|rlhflow_prm V2: K=5, unassigned 0; {q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {digit_alternative, digit_spread, digit_alternative_innovation}; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {zp, p}; {chosen_surprisal, realized_z, realized_drv}
- hard2verify|rlhflow_prm V1V2: K=5, unassigned 0; {logprob_margin, top15_turnover, top50_js, dominant_freq16}; {p, q15_H1, q15_VE1, true_tail50, energy_level}; {energy_innovation, bocpd_p0}; {digit_alternative, digit_spread, digit_alternative_innovation}; {chosen_surprisal, realized_z, realized_drv}
- hard2verify|rlhflow_prm V1g: K=4, unassigned 0; {energy_innovation, top15_turnover, top50_js, dominant_freq16, bocpd_p0}; {p, q15_H1, q15_VE1, logprob_margin, true_tail50, energy_level}; {chosen_surprisal, realized_z, realized_drv}; {digit_alternative, digit_spread, digit_alternative_innovation}

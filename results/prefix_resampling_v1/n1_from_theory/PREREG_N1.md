# PREREG N1: reader state at the first error (K / U / silent)

Written 2026-12-19 23:30 UTC, before any label-joined number was computed. Only the structure was checked: step counts match the gold files, and PRMBench error_steps are 1-based.

## Data (stored, CPU only)
- Token tables TOK_{processbench,prmbench}_C.npz (reader Qwen2.5-Math-7B-Instruct, teacher forcing). Per token: cs = -log p(x), ex = excess surprisal on the top-50 q scale, ve = varentropy.
- Entropy per token: H_t = cs_t - ex_t. This approximation is off by log(top-50 mass), which is small.
- Labels: PB from crop_ares_v1/gold/processbench.json (first False = first error). PRMBench from prmbench_C_labels.json (error_steps, 1-based).
- Population: the dev split of SPLIT.json for both benchmarks.
- PB writer: from HF Qwen/ProcessBench, field `generator`.

## Step statistics (label-free)
- Z_j = sum(ex) / sqrt(sum(ve) + 0.01 n). This is the realized_z core, without the despike.
- L_j = Top10 mean of H_t in the step. This is the level readout of the bank.
- Detrend: subtract the pooled median by step index (cap 9) over all dev steps of the benchmark.
- Thresholds: the pooled quantile q of the detrended Z and L over all dev steps. Primary q = .75; sensitivity q = .66 and .85.

## Classes of a step
| class | rule | theory reading |
|---|---|---|
| K | Z >= z_q and L < l_q | the reader is confident and rejects the text |
| KU | Z >= z_q and L >= l_q | both fire |
| U | Z < z_q and L >= l_q | the reader is unsure |
| S (silent) | both below | candidate M, or a weak signal |
| M-strict | S and L < pooled q.25 and Z < pooled median | the reader is confident and agrees with the text |

## Comparison
- Error steps = the first error step of each wrong answer.
- Reference = correct steps (before the first error in wrong answers, and all steps of clean answers). They are reweighted to match the error steps on relative-position decile x ntok tercile.
- Excess = share(error) - share(matched correct).
- Bootstrap: 2000 draws, clustered by the SPLIT group, seed 20261219.

## Predictions
- P1: the excess of K+KU is larger on PRMBench than on PB. The CI of the difference excludes 0.
- P2: the share of S among errors is larger on PB than on PRMBench. The CI of the difference excludes 0.
- P3 (weak): the excess of U is larger on PB than on PRMBench.
- P4 (secondary, PB only): the K+KU excess is ordered Llama > other Qwen > Qwen2.5-Math-7B-Instruct (self).

## Verdict
- SUPPORTED: P1 and P2 both hold.
- CONTRADICTED: the CI of the P1 difference is < 0, or the CI of the P2 difference is < 0.
- INCONCLUSIVE: any other result.

## Reported for planning, not tested
- The M-strict share of PB errors. This is a rough upper bound on the errors that no telemetry of this reader can catch at this operating point.

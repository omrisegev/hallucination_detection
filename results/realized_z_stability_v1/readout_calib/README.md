# Readout calibration on synthetic V6-V8 (2026-11-29, Omri OK 2026-11-29)

- `calib.py`: position x length stratified AUC (strata = step index capped at 9 x log-ntok tercile) for 8 readouts
  (top1/2/5/10/20, mean, median, p90) of the 11 token channels. Synthetic: V6/V7/V8 dev answers, positive = planted
  step k, negatives = steps before k. Real: C pools, dev and test sides, positive = first gold error, negatives = steps
  before it and all steps of clean answers. Output `CALIB.json`.
- `select.py`: choice from synthetic only (orientation = sign of synthetic top10; mean over the 6 synthetic cells);
  global rule (one readout for all channels) and per-channel rule; scored on real. Output `SELECTION.json`.
- Data: PC `hd_collection_data/ssl_one_experiment_v1/{steps,inputs}` staged to the cloud.

| rule | PB test (mean of 11 channels) | PRMB test |
|---|---|---|
| Top10 (now) | .646 | .704 |
| global (mean) | .666 | .719 |
| per channel | .680 | .730 |

- chosen_surprisal: synthetic keeps Top10 (PB test .709, PRMB .842). realized_z/realized_drv are step-level, not in the 8-readout family.
- Synthetic vs real readout ranking: median per-channel Spearman .79 (PB test), .81 (PRMB test). V6 alone ~0.
- Gains come from weak channels (energy_innovation, top50_js, bocpd_p0). Single-channel AUC only; fusion (L-SML + GAP) not run.

## Fusion check (`fusion.py`, `FUSION.json`, Omri OK 2026-11-29)
Method of record (R0, L-SML fit on the pool, GAP) with the frozen readouts. Paired clustered bootstrap, 2000 draws.

| arm | PRMB test PRMScore | delta [95% CI] | PB test macro SLA | delta [95% CI] |
|---|---|---|---|---|
| Top10 (method of record) | 68.05 (parity OK) | - | 38.69 | - |
| global (mean) | 63.65 | -4.40 [-5.16, -3.60] | 34.07 | -4.62 [-8.35, -0.86] |
| per channel | 67.45 | -0.60 [-1.26, +0.03] | 37.75 | -0.95 [-4.24, +2.45] |

- Dev: per channel PRMB -1.40 [-2.05, -0.78], PB SLA +2.04 [-1.21, +5.31]. PB avg F1 = 0 in every arm (no gate).
- Verdict: the single-channel stratified-AUC gain does not reach the fused score. Keep Top10.

"""RESULTS.json -> TABLES.md (no computation beyond formatting)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())
PRMS = list(R['cells'])
NAME = {'qwen_prm_7b': 'Qwen-PRM-7B', 'qwen_prm_72b': 'Qwen-PRM-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
SUBS = ['gsm8k', 'math', 'olympiadbench', 'omnimath']
nm = lambda r: r.replace(' | ', ': ')
f = lambda x: '' if x is None else f'{x:.1f}'
L = ['# GSP (frozen C4.U) on ProcessBench: first-error rules (2026-11-08)', '',
     'Development evidence: ProcessBench was inspected before. One PRM per cell. Script `run.py`, numbers `RESULTS.json`,',
     'gates `PARITY.json`. F1 = harmonic mean of accuracy on erroneous answers (exact first-error step) and on correct',
     'answers ("no error"), per subset, then averaged over the 4 subsets. "err acc" and "corr acc" are the subset means.', '']
rules = list(R['cells'][PRMS[0]]['rules'])
L += ['## 1. Average F1 per rule and PRM', '', '| rule | access | ' + ' | '.join(NAME[p] for p in PRMS) + ' |',
      '|---|---|' + '---|' * len(PRMS)]
for r in rules:
    acc = R['cells'][PRMS[0]]['rules'][r]['access']
    L.append(f'| {nm(r)} | {acc} | ' + ' | '.join(f(R['cells'][p]['rules'][r]['avg_f1']) for p in PRMS) + ' |')
L.append('| published PRM (ProcessBench paper / model card) | | ' + ' | '.join(f(R['cells'][p]['published_prm_avg_f1']) for p in PRMS) + ' |')
L += ['', '## 2. Accuracy on erroneous vs correct answers (subset means) and share predicted "no error"', '',
      '| rule | ' + ' | '.join(f'{NAME[p]} err / corr / no-err%' for p in PRMS) + ' |', '|---|' + '---|' * len(PRMS)]
for r in rules:
    cells = []
    for p in PRMS:
        x = R['cells'][p]['rules'][r]
        cells.append(f"{x['error_acc']:.1f} / {x['correct_acc']:.1f} / {100 * x['pred_no_error_share']:.0f}")
    L.append(f'| {nm(r)} | ' + ' | '.join(cells) + ' |')
L += ['', 'Gold share of erroneous answers: ' + ', '.join(
    f"{NAME[p]} {100 * R['cells'][p]['gsp']['gold_error_answer_share']:.0f}%" for p in PRMS), '']
L += ['## 3. Per subset F1', '']
for p in PRMS:
    L += [f'### {NAME[p]}', '', '| rule | ' + ' | '.join(SUBS) + ' | avg |', '|---|' + '---|' * 5]
    for r in rules:
        x = R['cells'][p]['rules'][r]
        L.append(f'| {nm(r)} | ' + ' | '.join(f(x['subsets'][s]['f1']) for s in SUBS) + f" | {f(x['avg_f1'])} |")
    L.append('')
L += ['## 4. Paired bootstrap (1,000 draws, question-clustered, subset-stratified): average F1 difference', '',
      '| PRM | contrast | delta | 95% CI |', '|---|---|---|---|']
for p in PRMS:
    for b in R['cells'][p]['bootstrap']:
        L.append(f"| {NAME[p]} | {nm(b['contrast'])} | {b['delta']:+.1f} | [{b['ci_low']:+.1f}, {b['ci_high']:+.1f}] |")
L += ['', '## 5. GSP fit and ranking quality', '',
      '| PRM | groups | estimated step prevalence | mean count | answers with count 0 | steps with posterior > .5 | within-AUC GSP / PRM / Oct22 |',
      '|---|---|---|---|---|---|---|']
for p in PRMS:
    g, w = R['cells'][p]['gsp'], R['cells'][p]['within_auc']
    L.append(f"| {NAME[p]} | {g['n_groups']} | {g['prevalence']:.3f} | {g['mean_count']:.2f} | {100 * g['zero_count_share']:.1f}% | "
             f"{100 * g['posterior_gt_half_step_share']:.1f}% | {w['GSP']:.3f} / {w['PRM']:.3f} / {w['Oct22']:.3f} |")
L += ['', 'Within-AUC: per erroneous answer with first error at step >= 1, AUC of the first-error step against the steps',
      'before it, averaged (pb_metrics.within_auc_per_answer).', '',
      f"Gates: {sum(x['ok'] for x in R['parity'])} of {len(R['parity'])} pass (`PARITY.json`)."]
(HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
READ = """## 0. Reading (development evidence, ProcessBench inspected before)

- **GSP's own count fails on ProcessBench.** It almost never says "no error" (count 0 in 0.0-0.3% of answers; accuracy
  on correct answers 0.0-0.7%), so its F1 is 0.0-1.3 although 35% of answers are correct. The posterior > .5 and
  prevalence-quantile thresholds on GSP's scores also rarely say "no error" (0-9% of answers; F1 0.2-30.7).
- **Best label-free rule for GSP: the PRM's gate and count, GSP's order (NC, the rule of the stored Oct 22 numbers).**
  69.7 / 75.6 / 42.6 / 29.8 vs the PRM alone 72.9 / 78.2 / 52.6 / 29.2: below it on 3 PRMs (-3.3, -2.6, -10.0, CIs
  exclude 0), tied on RLHFlow (+0.7 [-0.9, +2.4]). Above the Oct 22 fusion under the same rule on Qwen-7B (+2.5) and
  Qwen-72B (+6.8), tied on PURE, below on RLHFlow (-3.2). Correct-answer accuracy is identical (the gate is the
  PRM's), so the loss is in locating the first error: error-answer accuracy 57.4 / 67.1 / 28.7 / 19.5 vs the PRM's
  61.9 / 71.2 / 39.0 / 19.1.
- **Label-calibrated (one global threshold, grouped 5-fold CV)** does not rescue GSP: 52.3 / 56.9 / 33.7 / 25.8 vs the
  PRM with the same calibration 73.2 / 79.6 / 56.7 / 31.8. GSP's score is built mostly from within-answer z-scores, so a
  single cell-wide threshold separates answers poorly.
- **Side result:** the PRM thresholded at the quantile set by GSP's estimated prevalence is mixed against the PRM's own
  0.5 rule: PURE +3.4 [+1.4, +5.3], Qwen-7B -2.5 [-3.9, -1.1], Qwen-72B 0.0, RLHFlow +0.8 (n.s.).
- **Within-answer ranking:** GSP is level with the PRM on the Qwen PRMs (.936 vs .939, .956 vs .951) and far below on
  PURE (.737 vs .925); on RLHFlow both are below .5 (.448, PRM .329).

"""
txt = (HERE / 'TABLES.md').read_text()
i = txt.index('## 1.')
(HERE / 'TABLES.md').write_text(txt[:i] + READ + txt[i:])

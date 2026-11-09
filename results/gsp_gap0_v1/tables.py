"""RESULTS.json -> TABLES.md (formatting only). A hand-written reading, READING.md, is placed first when present."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
P = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PN = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
BN = {'prmbench': 'PRMBench', 'socratic': 'Socratic', 'hard2verify': 'Hard2Verify', 'processbench': 'ProcessBench'}
V = ['C4.U (frozen)', 'GAP0-median', 'GAP0-fixed', 'ABS-fixed']
L = ['# GAP that can flag nothing: results (2026-11-08)', '',
     'Development evidence: all 16 cells were inspected before. Label-free fits; labels only score. Protocol (written',
     'before the run): `PROTOCOL.md`. Numbers: `RESULTS.json`; gates: `PARITY.json`.', '']
rd = HERE / 'READING.md'
if rd.exists():
    L += [rd.read_text().strip(), '']

L += ['## 1. Estimation: estimated vs true error rate', '',
      'PRMBench / Socratic / Hard2Verify: step prevalence (estimated / true), flags per answer vs true errors per answer,',
      'share of answers with no flag vs truly error-free, and mean |flags - true errors| per answer.', '']
for b in ('prmbench', 'socratic', 'hard2verify'):
    L += [f'### {BN[b]}', '', '| PRM | method | prevalence est / true | flags / true errors per answer | no-flag / error-free answers | count MAE |',
          '|---|---|---|---|---|---|']
    for p in P:
        for v in V:
            e = R[f'{b}|{p}'][v]['estimate']
            L.append(f"| {PN[p]} | {v} | {e['prevalence_estimated']:.3f} / {e['prevalence_true']:.3f} | {e['mean_flags']:.2f} / "
                     f"{e['mean_true_errors']:.2f} | {100 * e['zero_flag_share']:.1f}% / {100 * e['error_free_share_true']:.1f}% | {e['count_mae']:.2f} |")
    L.append('')
L += ['### ProcessBench (only the first error is labelled)', '',
      '| PRM | method | step prevalence est | answers with count 0 / truly correct | flags per answer |', '|---|---|---|---|---|']
for p in P:
    for v in V:
        e = R[f'processbench|{p}'][v]['estimate']
        L.append(f"| {PN[p]} | {v} | {e['prevalence_estimated']:.3f} | {100 * e['answers_count0']:.1f}% / {100 * e['answers_correct_true']:.1f}% | {e['mean_flags']:.2f} |")
L += ['', '## 2. Flagging quality', '', 'PRMBench / Socratic / Hard2Verify: the official metric of `c4u_external_v1` (PRMBench PRMScore,',
      'Socratic PRMScore form, Hard2Verify its official row), with TPR / FPR. ProcessBench: average F1 of the first flagged step.', '']
for b in ('prmbench', 'socratic', 'hard2verify'):
    L += [f'### {BN[b]}', '', '| method | ' + ' | '.join(f'{PN[p]} official (TPR/FPR)' for p in P) + ' |', '|---|' + '---|' * 4]
    for v in V:
        L.append(f'| {v} | ' + ' | '.join(
            f"{R[f'{b}|{p}'][v]['count']['official']:.2f} ({R[f'{b}|{p}'][v]['count']['TPR']:.0f}/{R[f'{b}|{p}'][v]['count']['FPR']:.0f})"
            for p in P) + ' |')
    L.append('| within-AUC of the rank | ' + ' | '.join(
        ' / '.join(f"{R[f'{b}|{p}'][v]['count']['within_auc']:.3f}" for v in V) for p in P) + ' |')
    L.append('')
L += ['### ProcessBench', '', '| method | ' + ' | '.join(f'{PN[p]} F1 (err / corr acc)' for p in P) + ' |', '|---|' + '---|' * 4]
for v in V + ['PRM native', 'GSP, PRM gate + count']:
    L.append(f'| {v} | ' + ' | '.join(
        f"{R[f'processbench|{p}'][v]['count']['avg_f1']:.1f} ({R[f'processbench|{p}'][v]['count']['error_acc']:.0f} / "
        f"{R[f'processbench|{p}'][v]['count']['correct_acc']:.0f})" for p in P) + ' |')
L.append('| (readout: first step with posterior > .5) | ' + ' | '.join(
    ' / '.join(f"{R[f'processbench|{p}'][v]['posterior > .5']['avg_f1']:.1f}" for v in V[1:]) for p in P) + ' |')
L += ['', '## 3. ProcessBench paired bootstrap (1,000 draws, question-clustered, subset-stratified), average F1', '',
      '| PRM | contrast | delta | 95% CI |', '|---|---|---|---|']
for p in P:
    for x in R[f'processbench|{p}']['bootstrap']:
        L.append(f"| {PN[p]} | {x['contrast']} | {x['delta']:+.1f} | [{x['ci_low']:+.1f}, {x['ci_high']:+.1f}] |")
L += ['', '## 4. Fixed point', '', '| cell | GAP0-fixed iterations (converged) | ABS-fixed iterations (converged) |', '|---|---|---|']
for k, c in R.items():
    L.append(f"| {k} | {c['GAP0-fixed']['fit']['iters']} ({c['GAP0-fixed']['fit']['converged']}) | "
             f"{c['ABS-fixed']['fit']['iters']} ({c['ABS-fixed']['fit']['converged']}) |")
(HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))

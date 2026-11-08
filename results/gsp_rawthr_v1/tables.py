"""RESULTS.json -> TABLES.md (formatting only; READING.md first when present)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
BN = {'prmbench': 'PRMBench', 'socratic': 'Socratic', 'hard2verify': 'Hard2Verify', 'processbench': 'ProcessBench'}
ARMS = ['Z+GAP', 'Z+LF', 'GL+LF', 'Z+CV', 'GL+CV']
AN = {'Z+GAP': 'frozen C4.U (answer-z inputs, GAP votes)', 'Z+LF': 'answer-z inputs, label-free per-feature thresholds',
      'GL+LF': 'global inputs, label-free per-feature thresholds', 'Z+CV': 'answer-z inputs, label-calibrated thresholds (CV)',
      'GL+CV': 'global inputs, label-calibrated thresholds (CV)'}
L = ['# Per-feature thresholds on un-normalized data, fed to C4.U (Qwen-PRM-7B only, 2026-11-09)', '',
     'Development evidence, one PRM: a feel for the idea, not a selection. Script `run.py`; numbers `RESULTS.json`.', '']
if (HERE / 'READING.md').exists():
    L += [(HERE / 'READING.md').read_text().strip(), '']
L += ['## 1. Results per benchmark', '',
      '| benchmark | arm | metric | TPR / FPR or err / corr acc | prevalence est / true | flags / true errors | no-flag / error-free |',
      '|---|---|---|---|---|---|---|']
for b, c in R.items():
    for a in ARMS + (['PRM native', 'GSP, PRM gate + count'] if b == 'processbench' else []):
        m = c[a]['count']; e = c[a].get('estimate', {})
        if b == 'processbench':
            est = f"{e['prevalence_estimated']:.3f} / -" if e else ''
            nf = f"{100 * e['answers_count0']:.1f}% / {100 * e['answers_correct_true']:.1f}%" if e else ''
            L.append(f"| {BN[b]} | {AN.get(a, a)} | F1 {m['avg_f1']:.1f} | {m['error_acc']:.1f} / {m['correct_acc']:.1f} | {est} | {e.get('mean_flags', float('nan')):.2f} / - | {nf} |")
        else:
            L.append(f"| {BN[b]} | {AN[a]} | {m['official']:.2f} | {m['TPR']:.1f} / {m['FPR']:.1f} | {e['prevalence_estimated']:.3f} / "
                     f"{e['prevalence_true']:.3f} | {e['mean_flags']:.2f} / {e['mean_true_errors']:.2f} | "
                     f"{100 * e['zero_flag_share']:.1f}% / {100 * e['error_free_share_true']:.1f}% |")
L += ['', '## 2. Information per feature: within-answer z vs global value (labels used, descriptive)', '',
      'Direction-free AUC on the labelled steps (ProcessBench: the first error against the steps before it, plus all steps',
      'of correct answers). The answer-level AUC (does the answer contain an error, from the answer\'s max or min) is',
      'confounded by answer length, since longer answers contain more errors and have larger maxima; read it with care.', '']
for b, c in R.items():
    L += [f'### {BN[b]}', '', '| feature | step AUC answer-z | step AUC global | answer AUC answer-z | answer AUC global |', '|---|---|---|---|---|']
    for r in c['diagnostic']:
        L.append(f"| {r['column']} | {r['step_auc_answer_z']:.3f} | {r['step_auc_global']:.3f} | {r['answer_auc_answer_z']:.3f} | {r['answer_auc_global']:.3f} |")
    L.append('')
(HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L[:40]))

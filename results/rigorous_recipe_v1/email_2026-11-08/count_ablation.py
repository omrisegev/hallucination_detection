"""Count ablation for the advisor email (2026-11-08): does the GSP (frozen C4.U) ranking hold out of domain, and
does its posterior count help or hurt there?

Per cell (PRMBench / Socratic / Hard2Verify x 4 PRMs, R1, as in c4u_external_v1):
  AUTO+GAP          AUTO ranking, GAP count                      (Oct 22 style)
  GSP rank + GAP    frozen C4.U ranking, GAP count               (ranking change only)
  GSP               frozen C4.U ranking, its own posterior count (full recipe)
  GSP rank + true   frozen C4.U ranking, top k_i with k_i = labelled number of errors (uses labels; reference only)
Official metric of each benchmark and within-answer AUC, on the same evaluated answers as Step 518.
No change to the recipe; CPU, stored data. Parity: AUTO+GAP and C4.U equal Step 518's FIXED.json, and on PRMBench
'GSP rank + GAP' / 'GSP rank + true' equal email NUMBERS.json.

  COLLECTION_DATA=/Users/osegev/Desktop/hd_collection_data python count_ablation.py   -> COUNT_ABLATION.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'c4u_external_v1'))
import run as X  # noqa: E402  (Step 518 code; importing does not run anything)

E, S8 = X.E, X.S8
FIXED = json.loads((HERE.parent / 'c4u_external_v1/FIXED.json').read_text())
NUM = json.loads((HERE / 'NUMBERS.json').read_text())


def topk_keep(c, s, k):
    f = np.zeros(c.off[-1], bool); keep = c.keep.astype(bool)
    for j, (a, b) in enumerate(zip(c.off[:-1], c.off[1:])):
        idx = np.flatnonzero(keep[a:b])
        kk = int(min(max(k[j], 0), len(idx)))
        if kk:
            f[a + idx[np.argsort(-s[a:b][idx], kind='stable')[:kk]]] = True
    return f


out, checks = {}, []
for bench, prm in X.CELLS:
    key = f'{bench}|{prm}|R1'
    c, ans_eval, Xm, ab, wk = X.load_cell(bench, prm, gates=False)
    meth, r = X.fit_rows(c, ans_eval, Xm, ab)
    tk = np.add.reduceat((c.err.astype(bool) & c.keep.astype(bool)).astype(int), c.off[:-1])
    rows = {'AUTO+GAP': meth['AUTO+GAP'], 'GSP rank + GAP': dict(score=r['rank'], F=S8.gap_flags(c, r['rank']), native=False),
            'GSP': meth['C4.U'], 'GSP rank + true count': dict(score=r['rank'], F=topk_keep(c, r['rank'], tk), native=False)}
    cell = {}
    for name, d in rows.items():
        o = X.row_metrics(c, ans_eval, d, X.stats(c, ans_eval, wk, d))
        cell[name] = dict(official=o['official'], within_auc=o['within_auc'], mean_flags=o['mean_flags'],
                          zero_flag_answers=o['zero_flag_answers'])
    clean = int(((tk == 0) & ans_eval).sum())
    cell['_info'] = dict(n_eval=int(ans_eval.sum()), clean_answers=clean,
                         gsp_zero_and_clean=int(((r['k'] == 0) & (tk == 0) & ans_eval).sum()),
                         prevalence_est=float(r['prevalence']))
    fx = FIXED[key]['methods']
    for a, b in (('AUTO+GAP', 'AUTO+GAP'), ('GSP', 'C4.U')):
        for m in ('official', 'within_auc'):
            d_ = abs(cell[a][m] - fx[b][m]); checks.append((f'{key} {a} {m} vs FIXED', d_)); assert d_ < 1e-9, (key, a, m)
    if bench == 'prmbench':
        nm = NUM['section2_prmbench'][prm]['C4U']
        for a, k_ in (('GSP rank + GAP', 'GAP'), ('GSP rank + true count', 'TRUE_COUNT')):
            d_ = abs(cell[a]['official'] - 100 * nm[k_]) if nm[k_] < 1.5 else abs(cell[a]['official'] - nm[k_])
            checks.append((f'{key} {a} vs NUMBERS', d_)); print('  parity', a, round(cell[a]['official'], 4), nm[k_])
    out[key] = cell
    print(key, {k: round(v['official'], 2) for k, v in cell.items() if not k.startswith('_')}, cell['_info'])

(HERE / 'COUNT_ABLATION.json').write_text(json.dumps(dict(cells=out, parity=[dict(check=a, diff=b) for a, b in checks]), indent=1))
print('parity checks', len(checks), 'max diff', max(d for _, d in checks))

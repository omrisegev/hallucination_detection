"""Step 507: the within-group rules C4-C9 and C10 on the changed input banks (Omri 2026-11-05).

Rules (all min k = 0, the `_0` readout): C4 equal / C5 within-group SML / C6 first-eigenvector weights / C7 split
non-rank-one groups / C8 clip negative weights / C9 drop non-rank-one groups  -> within_group_sml/run.py:method;
C10 orientation from the group's own fit -> orientation_c10/run.py:method_c10. Code unchanged.
Input banks (one change each vs BASE = the 18 C10 columns; new columns built by run.py:new_column):
  BASE, DROP (col 11 removed), REP_<f> (col 11 -> f), ADD_<f> (f as col 18),
  ADD3 (all three new columns appended, 21 columns), DROP_ADD3 (col 11 removed, three appended, 20 columns).
Parity: BASE reproduces within_group_sml/RESULTS.json C4_0..C9_0 and orientation_c10/RESULTS.json C10_0 exactly.
Measured per rule x bank: PRMScore, within-AUC, prevalence, K, groups, the new columns' groups; paired bootstrap
against the same rule on BASE and against C10 on BASE. Labels only score.
python run_rules.py [bench prm rep] -> rules/<bench>_<prm>_<rep>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as DF  # noqa: E402

W, R10, E, S8, M = DF.W, DF.R10, DF.E, DF.S8, DF.M
FEATS = DF.FEATS
RULES = [('EQ', 'C4'), ('SML', 'C5'), ('EIG', 'C6'), ('SPLIT', 'C7'), ('CLIP', 'C8'), ('DROP', 'C9'), ('C10', 'C10')]
REFW = json.loads((HERE.parent / 'within_group_sml/RESULTS.json').read_text())
REF10 = json.loads((HERE.parent / 'orientation_c10/RESULTS.json').read_text())
OUT = HERE / 'rules'


def banks(bench, prm, rep, c, X):
    nm = DF.names18(); cols = {}
    for f in FEATS:
        cols[f], _ = DF.new_column(bench, prm, rep, f, c.off, c.ids)
    B = {'BASE': (X, nm), 'DROP': (np.delete(X, 11, axis=1), nm[:11] + nm[12:])}
    for f in FEATS:
        Xr = X.copy(); Xr[:, 11] = cols[f]
        B[f'REP_{f}'] = (Xr, nm[:11] + [f] + nm[12:])
        B[f'ADD_{f}'] = (np.column_stack([X, cols[f]]), nm + [f])
    three = np.column_stack([cols[f] for f in FEATS])
    B['ADD3'] = (np.column_stack([X, three]), nm + list(FEATS))
    B['DROP_ADD3'] = (np.column_stack([np.delete(X, 11, axis=1), three]), nm[:11] + nm[12:] + list(FEATS))
    return B


def fit(c, X, ab, rule):
    return R10.method_c10(c, X, ab, flip=True) if rule == 'C10' else W.method(c, X, ab, rule)


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    key = f'{bench}|{prm}|{rep}'
    out, stt = {}, {}
    for bank, (Xb, na) in banks(bench, prm, rep, c, X).items():
        for rule, name in RULES:
            r = fit(c, Xb, ab, rule)
            stt[(bank, name)] = st(r['rank'], r['F0'])
            g = r['g']; ks = list(np.unique(g[g >= 0]))
            groups = [[na[j] for j in np.flatnonzero(g == k)] for k in ks]
            o = dict(**S8.point(c, stt[(bank, name)]), prev=r['prev'], K=r['K'], groups=groups, cross_w=list(r['cross_w']))
            new = [j for j, n in enumerate(na) if n in FEATS]
            if new:
                o['new_groups'] = [groups[ks.index(int(g[j]))] for j in new]
            if bank == 'BASE':
                ref = (REF10[key]['C10_0'] if name == 'C10' else REFW[key][f'{name}_0'])
                assert abs(o['gap_prmscore'] - ref['gap_prmscore']) < 1e-9 and abs(o['within_auc'] - ref['within_auc']) < 1e-12, f'parity {key} {name}'
            out[f'{bank}|{name}'] = o
    for (bank, name), s in stt.items():
        if bank != 'BASE':
            out[f'{bank}|{name}']['minus_same_rule_BASE'] = S8.boot(c, s, stt[('BASE', name)], Wa)
        if (bank, name) != ('BASE', 'C10'):
            out[f'{bank}|{name}']['minus_C10_BASE'] = S8.boot(c, s, stt[('BASE', 'C10')], Wa)
    return out


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    OUT.mkdir(exist_ok=True)
    for b, p, rep in cells:
        t = time.time(); r = run(b, p, rep)
        (OUT / f'{b}_{p}_{rep}.json').write_text(json.dumps(r, indent=1, default=float))
        print(f'{b} {p} {rep} {time.time() - t:.0f}s parity OK', flush=True)
        for k, o in r.items():
            d1 = o.get('minus_same_rule_BASE', {}).get('official'); d2 = o.get('minus_C10_BASE', {}).get('official')
            print(f"   {k:24s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} prev {o['prev']:.3f} K {o['K']}"
                  + (f"  -sameBASE {d1['delta']:+.2f}{np.round(d1['ci'], 2)}" if d1 else '')
                  + (f"  -C10 {d2['delta']:+.2f}{np.round(d2['ci'], 2)}" if d2 else '')
                  + (f"  new {o['new_groups']}" if k.startswith('ADD3') or k.startswith('DROP_ADD3') else ''), flush=True)


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

"""Step 506, part B/C: do the earlier failed threshold attempts work once dominant_freq16 is replaced by a
continuous channel? Only the REP_<f> arms (column 11 replaced; run.py:new_column builds it). Everything else is the
earlier code unchanged:
  B  C12 global-threshold curve (global_votes_c12/run.py: c10_state, fit_from_votes, votes_global, pick_q):
     label-free prevalence over q in QS on the per-answer-z values (A) and, PRMBench, on global values (G);
     the pre-declared flat-region rule pick_q; labelled PRMScore per q as a diagnostic only.
  C  threshold study B (threshold_study/B_labelfree/run.py:run), all its label-free vote rules, with X_override
     and, PRMBench, G16_override (global rank->normal of the filled raw risk in place of dominant_freq16).
python run_thresholds.py <feat> [bench prm rep] -> thresholds/<bench>_<prm>_<rep>_<feat>.json (+ _c12.json)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
RR = HERE.parent


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


sys.path.insert(0, str(RR)); sys.path.insert(0, str(RR / 'threshold_study/B_labelfree'))
RB = _load('rr_tsB_run', RR / 'threshold_study/B_labelfree/run.py')
DF = _load('rr_df_run', HERE / 'run.py')
R12, C, W, E, S8, M = RB.R12, RB.C, RB.W, RB.E, RB.S8, RB.M
OUT = HERE / 'thresholds'


def inputs(bench, prm, rep, feat):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep)
    col, _ = DF.new_column(bench, prm, rep, feat, c.off, c.ids)
    Xr = X.copy(); Xr[:, 11] = col
    G16 = None
    if bench == 'prmbench':
        T = np.load(HERE / 'inputs_three_v2' / f'THREE_{bench}_{prm}.npz')
        raw = DF.fill_answer_mean(-T[feat].astype(float), c.off)
        cc = C.Cell(prm); assert cc.names16[9] == 'dominant_freq16'
        G16 = cc.G16.copy(); G16[:, 9] = norm.ppf((rankdata(raw) - .5) / len(raw))     # col 11 = G16[:, 9]
    return c, ans_eval, Xr, ab, wk, G16


def c12_curve(bench, prm, rep, c, ans_eval, X, ab, wk, G16):
    off = c.off
    s, g, Xo, Vgap = R12.c10_state(c, X, ab)
    absv = {j: np.where(ab[j], 1., -1.) for j in ab}
    signs = np.sign([np.corrcoef(Xo[:, j], X[:, j])[0, 1] for j in range(X.shape[1])])
    ins = {'A': Xo}
    if G16 is not None:
        Xg = Xo.copy(); Xg[:, 2:] = G16 * signs[2:]; ins['G'] = Xg
    f10 = R12.fit_from_votes(c, Xo, g, Vgap)
    F10 = R12.flags(c, f10, np.add.reduceat(f10['P'], off[:-1]))

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    base = S8.point(c, st(f10['rank'], F10))['gap_prmscore']
    out = dict(rep_c10_prmscore=base, rep_c10_prev=f10['prev'])
    for key, Xin in ins.items():
        cur = []
        for q in R12.QS:
            f = R12.fit_from_votes(c, Xo, g, R12.votes_global(Xin, ab, q, absv))
            F = R12.flags(c, f, np.add.reduceat(f['P'], off[:-1]))
            cur.append(dict(q=q, prev=f['prev'], diag_prmscore=S8.point(c, st(f['rank'], F))['gap_prmscore']))
        out[key] = dict(curve=cur, chosen_q=R12.pick_q([d['prev'] for d in cur]),
                        prev_range=float(max(d['prev'] for d in cur) - min(d['prev'] for d in cur)),
                        best_diag_minus_rep=float(max(d['diag_prmscore'] for d in cur) - base))
    return out


def main():
    feat = sys.argv[1]
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 2:
        cells = [tuple(sys.argv[2:5])]
    OUT.mkdir(exist_ok=True)
    for b, p, rep in cells:
        t = time.time(); c, ans_eval, X, ab, wk, G16 = inputs(b, p, rep, feat)
        cur = c12_curve(b, p, rep, c, ans_eval, X, ab, wk, G16)
        (OUT / f'{b}_{p}_{rep}_{feat}_c12.json').write_text(json.dumps(cur, indent=1, default=float))
        print(f"{feat} {b} {p} {rep} C12: rep C10 {cur['rep_c10_prmscore']:.2f}", {k: (v['chosen_q'], round(v['prev_range'], 3), round(v['best_diag_minus_rep'], 2),
              [round(d['prev'], 3) for d in v['curve']]) for k, v in cur.items() if k in ('A', 'G')}, flush=True)
        cl = RB.Cell(b, p, rep, X_override=X, G16_override=G16)
        RB.run(b, p, rep, cl=cl, out_path=OUT / f'{b}_{p}_{rep}_{feat}.json')
        print(f'{feat} {b} {p} {rep} done {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()

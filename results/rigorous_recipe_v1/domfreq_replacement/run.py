"""Step 506: replace or add a continuous "change" channel in C10 (min k = 0).

Inputs: inputs_three_v2/THREE_<bench>_<prm>.npz (other computer, export_three_v2, sha256 checked against MANIFEST.json).
Features JS_flat16, JS_sent32, SUR_sent8; risk = -value (MANIFEST). PRMBench: every step in INPUTS order; NaN only on
steps with zero tokens, filled with the answer mean exactly as the bank fills its own channels. Socratic: no NaN.
A new column is built like the bank's columns of the same representation:
  R0: answer_z(filled risk);   R1 (PRMBench headline): answer_z(rank->normal over the whole cell of filled risk).
Arms (ONE change each vs C10, which is orientation_c10/run.py:method_c10 unchanged):
  DROP      column 11 (dominant_freq16) removed                     -- bridge / fragility of dominant_freq16
  REP_<f>   column 11 replaced by feature f
  ADD_<f>   feature f appended as column 18
Measured: PRMScore, within-AUC, paired bootstrap vs C10 (and REP vs DROP = fragility of the new column), partition,
the new column's group and its cross weight, prevalence. Label-free properties of the new column: modal share,
distinct values, orientation sign, group flip. Labels are used only to score.
python run.py [bench prm rep] -> RESULTS.json, run.log (stdout)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402

_s = importlib.util.spec_from_file_location('rr_c10_run', HERE.parent / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(_s); sys.modules['rr_c10_run'] = R10; _s.loader.exec_module(R10)
W, E, S8, M = R10.W, C.E, C.S8, C.M
FEATS = ('JS_flat16', 'JS_sent32', 'SUR_sent8')
REF10 = json.loads((HERE.parent / 'orientation_c10/RESULTS.json').read_text())
LEVEL = ('q15_H1', 'q15_VE1', 'logprob_margin', 'true_tail50', 'energy_level')


def names18():
    B = np.load(C.BUNDLE / 'INPUTS_qwen_prm_7b.npz')
    return ['zPRM', 'rawPRM'] + [str(x)[4:] for x in B['names34'][18:34]]


def fill_answer_mean(v, off):
    v = np.asarray(v, float).copy()
    for a, b in zip(off[:-1], off[1:]):
        x = v[a:b]; m = np.isfinite(x)
        if not m.all():
            x[~m] = x[m].mean() if m.any() else 0.
    return v


def new_column(bench, prm, rep, feat, off, ids):
    """Feature column on C10's rows. Rows are matched answer by answer through the id (Socratic THREE ids are the
    bare uid; C10 Socratic ids may carry a prefix); within an answer the step order is the same (lengths asserted)."""
    T = np.load(HERE / 'inputs_three_v2' / f'THREE_{bench}_{prm}.npz')
    toff = T['offsets'].astype(np.int64); val = -T[feat].astype(float)
    pos = {str(u): j for j, u in enumerate(T['ids'])}
    raw = np.empty(off[-1])
    for a, u in enumerate(ids):
        u = str(u); j = pos[u] if u in pos else pos[u.split(':')[-1]]
        assert toff[j + 1] - toff[j] == off[a + 1] - off[a], f'{bench} {prm} answer {u}: step count'
        raw[off[a]:off[a + 1]] = val[toff[j]:toff[j + 1]]
    if bench == 'prmbench':
        assert np.array_equal(toff, off) and [str(u) for u in T['ids']] == [str(u) for u in ids]
    n_nan = int((~np.isfinite(raw)).sum())
    raw = fill_answer_mean(raw, off)
    if rep == 'R1':
        raw = norm.ppf((rankdata(raw) - .5) / len(raw))
    return E.answer_z(raw, off), n_nan


def props(x, s, Xo_sign):
    vals, cnt = np.unique(np.round(x, 9), return_counts=True)
    return dict(modal_share=float(cnt.max() / len(x)), distinct=int(len(vals)),
                orient_sign=int(1 if np.corrcoef(x, s)[0, 1] >= 0 else -1), final_sign=int(Xo_sign))


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    nm = names18()

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    arms = {'C10': (X, nm), 'DROP': (np.delete(X, 11, axis=1), nm[:11] + nm[12:])}
    nan_rows = {}
    for f in FEATS:
        col, nan_rows[f] = new_column(bench, prm, rep, f, off, c.ids)
        Xr = X.copy(); Xr[:, 11] = col
        arms[f'REP_{f}'] = (Xr, nm[:11] + [f] + nm[12:])
        arms[f'ADD_{f}'] = (np.column_stack([X, col]), nm + [f])
    res, stt = {}, {}
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    for a, (Xa, na) in arms.items():
        r = R10.method_c10(c, Xa, ab, flip=True)
        stt[a] = st(r['rank'], r['F0'])
        g = r['g']; ks = list(np.unique(g[g >= 0]))
        groups = [[na[j] for j in np.flatnonzero(g == k)] for k in ks]
        o = dict(**S8.point(c, stt[a]), prev=r['prev'], K=r['K'], groups=groups, cross_w=r['cross_w'])
        new = {'REP': 11, 'ADD': 18}.get(a.split('_')[0])
        if new is not None:
            kn = int(g[new]); o['new_group'] = groups[ks.index(kn)]; o['new_group_w'] = r['cross_w'][ks.index(kn)]
            flipped = [fl for gi in r['groups'].values() for fl in gi.get('flipped', [])]
            sgn = (1 if np.corrcoef(Xa[:, new], r['s'])[0, 1] >= 0 else -1) * (-1 if new in flipped else 1)
            o['props'] = props(Xa[:, new], r['s'], sgn)
            lev = [j for j, n in enumerate(na) if n in LEVEL]
            o['corr_level_mean'] = float(np.corrcoef(Xa[:, new], Xa[:, lev].mean(1))[0, 1])
            o['max_abs_corr'] = max(((abs(float(np.corrcoef(Xa[:, new], Xa[:, j])[0, 1])), na[j]) for j in range(2, Xa.shape[1]) if j != new))
        if a == 'C10':
            ref = REF10[f'{bench}|{prm}|{rep}']['C10_0']
            assert abs(o['gap_prmscore'] - ref['gap_prmscore']) < 1e-9 and abs(o['within_auc'] - ref['within_auc']) < 1e-12, 'C10 parity'
            k11 = int(g[11]); o['dom_props'] = props(X[:, 11], r['s'], 0); o['dom_group_w'] = r['cross_w'][ks.index(k11)]
        res[a] = o
    for a in res:
        if a != 'C10':
            res[a]['minus_C10'] = S8.boot(c, stt[a], stt['C10'], Wa)
        if a.startswith('REP_'):
            res[a]['minus_DROP'] = S8.boot(c, stt[a], stt['DROP'], Wa)
    res['C10']['minus_DROP'] = S8.boot(c, stt['C10'], stt['DROP'], Wa)
    res['_nan_rows'] = nan_rows
    return res


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(f"{b} {p} {rep} {time.time() - t:.0f}s nan {r['_nan_rows']} | dom modal {r['C10']['dom_props']['modal_share']:.3f}"
              f" distinct {r['C10']['dom_props']['distinct']} group_w {r['C10']['dom_group_w']:+.2f}", flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            line = f"   {a:14s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} prev {o['prev']:.3f} K {o['K']}"
            for k in ('minus_C10', 'minus_DROP'):
                if k in o:
                    line += f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)} auc {o[k]['auc']['delta']:+.4f}"
            if 'new_group' in o:
                p_ = o['props']
                line += (f" | group w {o['new_group_w']:+.2f} {o['new_group']} | modal {p_['modal_share']:.3f} distinct {p_['distinct']}"
                         f" sign {p_['final_sign']:+d} r_level {o['corr_level_mean']:+.2f} max|r| {o['max_abs_corr'][0]:.2f} {o['max_abs_corr'][1]}")
            print(line, flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

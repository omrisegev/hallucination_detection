"""Does within-answer normalization throw away information? Per-feature thresholds on the un-normalized data, fed to C4.U.
Omri, 2026-11-08: "the real problem is the normalization before the answer starts... if we choose a binarization thr per
feature and feed it to c4u, is there a chance it improves? run it on one model to get a feel."

One PRM (Qwen-PRM-7B), 4 benchmarks (PRMBench, Socratic, Hard2Verify, ProcessBench). Development evidence; a feel, not
a selection. C4.U's arithmetic via ../gsp_gap0_v1/run.py (bitwise parity to the frozen recipe is gated there and here).

Columns (18): 0 PRM log-odds risk, 1 PRM error probability p, 2-17 the 16 telemetry channels as their global
rank->normal value G over the cell (R1 before its per-answer z; digit channels over active steps).
Continuous inputs:  Z = R1 (answer-z, frozen)   |   GL = every column standardized over the cell, no per-answer step.
Votes (+1 = error):
  GAP  frozen C4.U votes
  LF   label-free per-feature threshold: each column oriented by its C4 sign, flagged above its own quantile chosen so the
       column flags the same share of steps as the PRM's own rule (p > .5); columns 0-1 vote p > .5
  CV   label-calibrated per-feature threshold and direction: max balanced accuracy on the training answers of a
       5-fold split grouped by source question; C4.U then fits on all answers without labels; each answer is scored
       by the fit whose thresholds did not see it
Arms: Z+GAP (frozen), Z+LF, GL+LF, Z+CV, GL+CV.

    python run.py      -> RESULTS.json, PARITY.json, run.log  (tables.py -> TABLES.md)
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
_argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location('gap0_run', WT / 'results/gsp_gap0_v1/run.py')
G0 = importlib.util.module_from_spec(_s); sys.modules['gap0_run'] = G0; _s.loader.exec_module(G0)
sys.argv = _argv
FU, E, PB, PM = G0.FU, G0.E, G0.PB, G0.PB.PM
PRM = 'qwen_prm_7b'
BENCHES = ['prmbench', 'socratic', 'hard2verify', 'processbench']
ARMS = [('Z', 'GAP'), ('Z', 'LF'), ('GL', 'LF'), ('Z', 'CV'), ('GL', 'CV')]
FOLDS, NQ = 5, 51
PAR = []


def gate(name, ok, detail=''):
    PAR.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


def std(x):
    return (x - x.mean()) / x.std()


def auc(y, s):
    v = PM.auc(y, s)
    return np.nan if v is None else v


# ---------------------------------------------------------------------------------------------------- data
def load(bench):
    L = G0.load(bench, PRM); c, X = L['c'], L['X']; off = c.off; na = len(off) - 1
    if bench == 'processbench':
        D = L['D']; p = 1 - D['r']; lab = D['labels']; lens = D['lens']
        y = np.zeros(off[-1], bool); inc = np.zeros(off[-1], bool)
        for i, (a, l) in enumerate(zip(off[:-1], lab)):
            if l == -1:
                inc[a:off[i + 1]] = True
            else:
                inc[a:a + l + 1] = True; y[a + l] = True          # prefix domain: first error vs steps before it
        ans_err = lab != -1; groups = PB.clusters(D['uids']); ans_eval = np.ones(na, bool)
    else:
        p = 1 - c.extra['reward'] if bench == 'prmbench' else c.arms['PRMPROB']
        ans_eval = L['ans_eval']
        inc = c.keep.astype(bool) & np.repeat(ans_eval, np.diff(off)); y = c.err.astype(bool)
        ans_err = np.add.reduceat((y & inc).astype(int), off[:-1]) > 0; groups = np.asarray(c.groups)
    p = np.asarray(p, float)
    gate(f'{bench} column 1 of R1 == standardized PRM error probability', np.abs(std(p) - X[:, 1]).max() < 1e-9)
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    R = np.column_stack([np.log(pc / (1 - pc)), p, L['G']])
    act = np.ones(R.shape, bool)
    for j in range(2, 18):
        nm = G0.AR.N16[j - 2]
        if nm in G0.AR.DIG:
            act[:, j] = L['act3'][:, G0.AR.DIG.index(nm)]
    XG = np.column_stack([std(R[:, j]) for j in range(18)])
    return dict(L=L, c=c, X=X, XG=XG, R=R, act=act, p=p, y=y, inc=inc, ans_err=ans_err, groups=groups, ans_eval=ans_eval)


# ---------------------------------------------------------------------------------------------------- diagnostic
def diagnostic(S):
    """Per column: direction-free step AUC (answer-z vs global) on the labelled steps, and direction-free answer AUC
    of the answer's maximum (does the answer contain an error?) - the per-answer z keeps only the shape."""
    c, off = S['c'], S['c'].off; inc, y = S['inc'], S['y']; aid = np.repeat(np.arange(len(off) - 1), np.diff(off))
    ok_ans = S['ans_eval'] & (np.add.reduceat(inc.astype(int), off[:-1]) > 0)
    names = ['PRM log-odds', 'PRM prob'] + G0.AR.N16; rows = []
    df = lambda a: np.nan if not np.isfinite(a) else max(a, 1 - a)
    for j in range(18):
        m = inc & S['act'][:, j]
        r = dict(column=names[j], step_auc_answer_z=df(auc(y[m], S['X'][m, j])), step_auc_global=df(auc(y[m], S['XG'][m, j])))
        for nm, M in (('answer_z', S['X']), ('global', S['XG'])):
            v = np.where(inc & S['act'][:, j], M[:, j], np.nan)
            hi = np.array([np.nanmax(v[a:b]) if np.isfinite(v[a:b]).any() else np.nan for a, b in zip(off[:-1], off[1:])])
            lo = np.array([np.nanmin(v[a:b]) if np.isfinite(v[a:b]).any() else np.nan for a, b in zip(off[:-1], off[1:])])
            k = ok_ans & np.isfinite(hi)
            r[f'answer_auc_{nm}'] = max(df(auc(S['ans_err'][k], hi[k])), df(auc(S['ans_err'][k], lo[k])))
        rows.append(r)
    del aid
    return rows


# ---------------------------------------------------------------------------------------------------- votes
def votes_lf(S, pr):
    """Label-free: each column flags the same share of its steps as the PRM's rule (p > .5), after C4 orientation."""
    p5 = S['p'] > .5; rho = p5.mean(); V = np.empty(S['R'].shape)
    V[:, 0] = V[:, 1] = np.where(p5, 1., -1.); thr = {}
    for j in range(2, 18):
        a = pr['sign'][j] * S['R'][:, j]; act = S['act'][:, j]
        t = float(np.quantile(a[act], 1 - rho)); thr[j] = t
        V[:, j] = np.where(act & (a > t), 1., -1.)
    return V, dict(rho=float(rho), thr=thr)


def fit_thresholds(S, train_rows):
    """Per column: direction and threshold with the best balanced accuracy on the training answers' labelled steps."""
    out = {}
    for j in range(18):
        m = train_rows & S['inc']; x = S['R'][m, j]; a = S['act'][m, j]; yy = S['y'][m]
        best = (-1, None, None)
        for d in (1., -1.):
            xs = d * x
            for t in np.unique(np.quantile(xs[a], np.linspace(0, 1, NQ))):
                f = a & (xs > t)
                ba = .5 * (f[yy].mean() + (~f[~yy]).mean())
                if ba > best[0]:
                    best = (ba, d, float(t))
        out[j] = dict(bal_acc_train=float(best[0]), direction=best[1], thr=best[2])
    return out


def votes_from(S, th):
    return np.column_stack([np.where(S['act'][:, j] & (th[j]['direction'] * S['R'][:, j] > th[j]['thr']), 1., -1.)
                            for j in range(18)])


# ---------------------------------------------------------------------------------------------------- arms
def run_arm(S, xin, vmode, pr_cache):
    c = S['c']; X = S['X'] if xin == 'Z' else S['XG']; ab = S['L']['ab']
    try:
        pr = pr_cache.setdefault(xin, G0.prep(c, X, ab))
    except FU.RecipeFailure as e:
        return dict(failure=str(e))
    info = dict(groups=[g.tolist() for g in pr['gid']], sign=pr['sign'].tolist())
    if vmode == 'GAP':
        r = G0.finish(c, G0.group_votes(pr['V0'], pr), pr)
    elif vmode == 'LF':
        V, info['lf'] = votes_lf(S, pr); r = G0.finish(c, G0.group_votes(V, pr), pr)
    else:
        off = c.off; na = len(off) - 1; aid = np.repeat(np.arange(na), np.diff(off))
        r = dict(rank=np.zeros(off[-1]), posterior=np.zeros(off[-1]), flags=np.zeros(off[-1], bool)); prevs, ths = [], []
        for tr, te in GroupKFold(FOLDS).split(np.zeros(na), groups=S['groups']):
            th = fit_thresholds(S, np.isin(aid, tr)); ths.append(th)
            f = G0.finish(c, G0.group_votes(votes_from(S, th), pr), pr); rows = np.isin(aid, te)
            for k in ('rank', 'posterior', 'flags'):
                r[k][rows] = f[k][rows]
            prevs.append(f['prevalence'])
        r['prevalence'] = float(np.mean(prevs)); info['cv'] = dict(prevalence_per_fold=prevs, thresholds=ths)
    out = G0.eval_cell(S['bench'], PRM, S['L'], r)
    out['info'] = info
    return out


def main():
    res = {'note': 'Development evidence; Qwen-PRM-7B only; a feel for the idea, not a selection.', 'cells': {}}
    for b in BENCHES:
        t0 = time.time(); S = load(b); S['bench'] = b
        pr0 = G0.prep(S['c'], S['X'], S['L']['ab']); ref = FU.c4u(S['c'], S['X'], S['L']['ab'])
        f0 = G0.finish(S['c'], G0.group_votes(pr0['V0'], pr0), pr0)
        gate(f'{b} frozen C4.U reproduced bitwise', np.array_equal(f0['flags'], ref['flags']) and np.array_equal(f0['rank'], ref['rank']))
        cell = {'diagnostic': diagnostic(S)}; cache = {'Z': pr0}
        for xin, vm in ARMS:
            cell[f'{xin}+{vm}'] = run_arm(S, xin, vm, cache)
        if b == 'processbench':
            D = S['L']['D']
            cell['PRM native'] = {'count': PB.metrics(D, PB.preds_from_flags(S['c'].off, D['native']))}
            cell['GSP, PRM gate + count'] = {'count': PB.metrics(D, PB.nc_preds(D, ref['rank'])[0])}
        key = 'avg_f1' if b == 'processbench' else 'official'
        print(b, f'{time.time() - t0:.0f}s', {k: round(v['count'][key], 2) for k, v in cell.items() if isinstance(v, dict) and 'count' in v},
              flush=True)
        res['cells'][b] = cell
    res['parity'] = PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print('DONE', sum(p['ok'] for p in PAR), 'of', len(PAR))


if __name__ == '__main__':
    main()

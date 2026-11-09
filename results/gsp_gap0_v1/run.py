"""GAP that can flag nothing (PROTOCOL.md, written before the run). 16 cells: PRMBench, Socratic, Hard2Verify,
ProcessBench x 4 PRMs. CPU, stored data, label-free fits; labels only score. Development evidence.

C4.U's arithmetic (frozen_c4u/c4u.py) is copied here with one hook: the +-1 step votes. With the original GAP votes
`gsp()` must reproduce FU.c4u bitwise (rank, posterior, flags) on every cell, else the run stops.

    python run.py        -> RESULTS.json, PARITY.json, run.log   (tables.py -> TABLES.md)
"""
import os
import sys
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '4')
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
RR = WT / 'results/rigorous_recipe_v1'


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


_argv = sys.argv; sys.argv = [sys.argv[0]]
RX = _load('c4u_external_run', RR / 'c4u_external_v1/run.py')          # loaders + PRMBench/Socratic/H2V metrics
PB = _load('c4u_processbench_run', WT / 'results/c4u_processbench_v1/run.py')   # ProcessBench loader + evaluator
sys.argv = _argv
FU, AR = RX.FU, RX.AR
assert PB.FU is FU
C, M, SC, W, E = FU.C, FU.M, FU.SC, FU.W, FU.E
FIXED = json.loads((RR / 'c4u_external_v1/FIXED.json').read_text())
VARIANTS = ['GAP0-median', 'GAP0-fixed', 'ABS-fixed']
BENCHES = ['prmbench', 'socratic', 'hard2verify', 'processbench']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PAR = []


def gate(name, ok, detail=''):
    PAR.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


# ------------------------------------------------------------------------------------- C4.U with a vote hook
def prep(c, X, ab):
    """Steps 1-4 of c4u.py, unchanged: L-SML partition/score, GAP votes V0, C4 signs, Parisi group weights, XG."""
    s, g, _ = C.lsml(X, X[:, 0])
    V0 = C.votes(SimpleNamespace(c=c), X, s, ab)
    sign = np.array([1.] + [1. if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -1. for j in range(1, X.shape[1])])
    Xo = np.column_stack([X[:, j] if sign[j] > 0 else -X[:, j] for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    ag = None; XG, ws, gid = [], [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k); wt = np.ones(len(idx))
        if len(idx) >= 3:
            wt = np.abs(FU.rank_one_offdiag(np.cov(Xo[:, idx].T)))
        wt = wt / wt.sum()
        if 0 in idx:
            ag = len(XG)
        xs = Xo[:, idx] @ wt
        XG.append((xs - xs.mean()) / xs.std()); ws.append(wt); gid.append(idx)
    if len(XG) < 3 or ag is None:
        raise FU.RecipeFailure(f'{len(XG)} groups, PRM group {ag}')
    return dict(s=s, g=g, V0=V0, sign=sign, XG=np.column_stack(XG), ws=ws, gid=gid, ag=ag)


def group_votes(V, pr):
    return np.column_stack([np.where(V[:, idx] @ wt > 0, 1., -1.) for idx, wt in zip(pr['gid'], pr['ws'])])


def finish(c, VG, pr):
    """Steps 5-8 of c4u.py, unchanged."""
    sp = M.spectral_binary(VG, anchor=pr['ag'])
    P = SC.posterior(VG, sp['psi'], sp['eta'], float(np.clip(sp['prevalence'], .01, .99)))
    rank = pr['XG'] @ W.lw(sp['psi'], sp['eta'])
    k = np.rint(np.add.reduceat(P, c.off[:-1])).astype(int)
    return dict(rank=rank, posterior=P, k=k, flags=E.topk_flags(rank, c.off, k), prevalence=float(sp['prevalence']),
                psi=sp['psi'], eta=sp['eta'])


def variant_votes(pr, ab, A, act, tau, use_gap):
    """Column 0: (GAP and) p > .5. Column 1: p > .5 (unchanged). Columns 2-17: (GAP and) absolute level > tau_j."""
    V0 = pr['V0']; V = V0.copy(); p5 = np.asarray(ab[1], bool)
    gap = lambda j: (V0[:, j] > 0) if use_gap else np.ones(len(V0), bool)
    V[:, 0] = np.where(gap(0) & p5, 1., -1.)
    for j in range(2, V.shape[1]):
        V[:, j] = np.where(gap(j) & act[:, j] & (A[:, j] > tau[j]), 1., -1.)
    return V


def run_variant(c, pr, ab, A, act, name):
    if name == 'GAP0-median':
        tau = {j: float(np.median(A[act[:, j], j])) for j in range(2, A.shape[1])}
        V = variant_votes(pr, ab, A, act, tau, True)
        return dict(finish(c, group_votes(V, pr), pr), tau=tau, iters=0, converged=True, trajectory=[])
    use_gap = name == 'GAP0-fixed'
    pi = float(np.clip(finish(c, group_votes(pr['V0'], pr), pr)['prevalence'], .01, .99)); traj = [pi]; conv = False
    for it in range(100):
        tau = {j: float(np.quantile(A[act[:, j], j], 1 - pi)) for j in range(2, A.shape[1])}
        VG = group_votes(variant_votes(pr, ab, A, act, tau, use_gap), pr)
        new = float(np.clip(M.spectral_binary(VG, anchor=pr['ag'])['prevalence'], .01, .99)); traj.append(new)
        if abs(new - pi) < 1e-4:
            pi, conv = new, True
            break
        pi = new
    tau = {j: float(np.quantile(A[act[:, j], j], 1 - pi)) for j in range(2, A.shape[1])}
    V = variant_votes(pr, ab, A, act, tau, use_gap)
    return dict(finish(c, group_votes(V, pr), pr), tau=tau, iters=it + 1, converged=conv, trajectory=traj)


# ------------------------------------------------------------------------------------- inputs per cell
def absolute_levels(G, act3, pr, n):
    """A[:, j] = C4 sign * global rank->normal channel (columns 2-17); act[:, j] = step counts for column j."""
    A = np.zeros((n, 18)); act = np.ones((n, 18), bool)
    for j in range(2, 18):
        A[:, j] = pr['sign'][j] * G[:, j - 2]
        nm = AR.N16[j - 2]
        if nm in AR.DIG:
            act[:, j] = act3[:, AR.DIG.index(nm)]
    return A, act


def load(bench, prm):
    if bench == 'processbench':
        D = PB.load_cell(prm)
        d = PB.RAW / PB.pf(prm) / 'bank_v3'; F = np.load(d / 'FEATURES.npz')
        names = [str(x) for x in F['names']]; act3 = F['digit_active'].astype(bool)
        G = PB.rank16(F['values'].astype(float), names, act3)
        return dict(c=D['c'], X=D['X'], ab=D['ab'], G=G, act3=act3, D=D)
    c, ans_eval, X, ab, wk = RX.load_cell(bench, prm, gates=False)
    if bench == 'prmbench':
        cell = C.Cell(prm); G, act3 = cell.G16, cell.digit_active
        assert np.array_equal(cell.off, c.off)
    else:
        F = np.load(RX.INP / bench / RX.ext(prm) / 'FEATURES.npz', allow_pickle=False)
        uids, off = F['uids'].astype(str), F['offsets'].astype(np.int64)
        names = [str(x) for x in F['names']]; act_all = F['digit_active'].astype(bool)
        Gall = RX.rank16(F['values'], names, act_all)
        pos = {u: j for j, u in enumerate(uids)}
        rows = np.concatenate([np.arange(off[pos[u]], off[pos[u] + 1]) for u in c.ids])
        G, act3 = Gall[rows], act_all[rows]
    return dict(c=c, X=X, ab=ab, G=G, act3=act3, ans_eval=ans_eval, wk=wk)


# ------------------------------------------------------------------------------------- metrics
def truth_and_estimate(c, ans_eval, r):
    """Estimated vs true error rate on the evaluated answers (PRMBench / Socratic / Hard2Verify)."""
    off = c.off; keep, err = c.keep.astype(bool), c.err.astype(bool); F = r['flags']
    em = np.repeat(ans_eval, np.diff(off)) & keep
    te = np.add.reduceat((err & keep).astype(int), off[:-1])[ans_eval]
    fe = np.add.reduceat((F & keep).astype(int), off[:-1])[ans_eval]
    return dict(prevalence_estimated=r['prevalence'], prevalence_true=float(err[em].mean()),
                flag_rate=float(F[em].mean()), mean_flags=float(fe.mean()), mean_true_errors=float(te.mean()),
                zero_flag_share=float((fe == 0).mean()), error_free_share_true=float((te == 0).mean()),
                count_mae=float(np.abs(fe - te).mean()))


def eval_cell(bench, prm, L, r):
    c = L['c']
    if bench == 'processbench':
        D = L['D']; off = c.off
        out = {'count': PB.metrics(D, PB.preds_from_flags(off, r['flags'])),
               'posterior > .5': PB.metrics(D, PB.first_above(off, r['posterior'], .5))}
        k = np.add.reduceat(r['flags'].astype(int), off[:-1])
        out['estimate'] = dict(prevalence_estimated=r['prevalence'], answers_count0=float((k == 0).mean()),
                               answers_correct_true=float((D['labels'] == -1).mean()), mean_flags=float(k.mean()))
        return out
    d = dict(score=r['rank'], F=r['flags'].astype(bool), native=False)
    st = RX.stats(c, L['ans_eval'], L['wk'], d)
    m = RX.row_metrics(c, L['ans_eval'], d, st)
    keep = {k: m[k] for k in ('official', 'TPR', 'FPR', 'within_auc', 'pooled_auroc', 'mean_flags', 'zero_flag_answers')}
    return {'count': keep, 'estimate': truth_and_estimate(c, L['ans_eval'], r)}


def run_cell(bench, prm):
    t0 = time.time(); key = f'{bench}|{prm}'
    L = load(bench, prm); c, X, ab = L['c'], L['X'], L['ab']
    # gate: the absolute levels are the R1 channels before their per-answer z-score
    dz = np.abs(np.column_stack([E.answer_z(L['G'][:, j], c.off) for j in range(16)]) - X[:, 2:]).max()
    gate(f'{key} answer-z of absolute levels == R1 columns 2-17', dz < 1e-9, dz)
    pr = prep(c, X, ab)
    base = finish(c, group_votes(pr['V0'], pr), pr)
    ref = FU.c4u(c, X, ab)
    gate(f'{key} hook reproduces frozen C4.U bitwise (rank, posterior, flags)',
         np.array_equal(base['rank'], ref['rank']) and np.array_equal(base['posterior'], ref['posterior'])
         and np.array_equal(base['flags'], ref['flags']))
    A, act = absolute_levels(L['G'], L['act3'], pr, len(X))
    res = {'C4.U (frozen)': base}
    for v in VARIANTS:
        res[v] = run_variant(c, pr, ab, A, act, v)
    out = {}
    for nm, r in res.items():
        o = eval_cell(bench, prm, L, r)
        o['fit'] = dict(prevalence=r['prevalence'], psi=np.asarray(r['psi']).round(4).tolist(),
                        eta=np.asarray(r['eta']).round(4).tolist(), iters=r.get('iters'), converged=r.get('converged'),
                        trajectory=[round(x, 5) for x in r.get('trajectory', [])],
                        vote_rate={j: float((variant_votes(pr, ab, A, act, r['tau'], nm != 'ABS-fixed')[:, j] > 0).mean())
                                   for j in range(18)} if 'tau' in r else None)
        out[nm] = o
    if bench == 'processbench':
        D = L['D']
        out['PRM native'] = {'count': PB.metrics(D, PB.preds_from_flags(c.off, D['native']))}
        out['GSP, PRM gate + count'] = {'count': PB.metrics(D, PB.nc_preds(D, base['rank'])[0])}
        pairs = {v: PB.preds_from_flags(c.off, res[v]['flags']) for v in VARIANTS}
        pairs['PRM native'] = PB.preds_from_flags(c.off, D['native'])
        pairs['GSP, PRM gate + count'] = PB.nc_preds(D, base['rank'])[0]
        out['bootstrap'] = PB.boot(D, PB.clusters(D['uids']), pairs,
                                   [(v, 'PRM native') for v in VARIANTS] + [(v, 'GSP, PRM gate + count') for v in VARIANTS])
    else:
        fx = FIXED[f'{bench}|{prm}|R1']['methods']['C4.U']['official']
        gate(f'{key} frozen C4.U official == c4u_external_v1 FIXED.json', abs(out['C4.U (frozen)']['count']['official'] - fx) < 1e-9,
             (out['C4.U (frozen)']['count']['official'], fx))
    print(key, f'{time.time() - t0:.0f}s',
          {k: round(v['count']['official' if bench != 'processbench' else 'avg_f1'], 2) for k, v in out.items() if 'count' in v},
          {k: round(v['estimate']['prevalence_estimated'], 3) for k, v in out.items() if 'estimate' in v}, flush=True)
    return out


def main():
    cells = [(b, p) for b in BENCHES for p in PRMS]
    if len(sys.argv) > 2:
        cells = [(sys.argv[1], sys.argv[2])]
    R = {'note': 'Development evidence (all 16 cells inspected before). Label-free fits; labels only score.',
         'c4u_sha256': PB.sha256(RR / 'frozen_c4u/c4u.py'), 'cells': {}}
    for b, p in cells:
        R['cells'][f'{b}|{p}'] = run_cell(b, p)
    R['parity'] = PAR + PB.PAR
    if len(sys.argv) <= 2:
        (HERE / 'RESULTS.json').write_text(json.dumps(R, indent=1, default=float))
        (HERE / 'PARITY.json').write_text(json.dumps(R['parity'], indent=1, default=float))
    print('DONE', sum(p['ok'] for p in R['parity']), 'of', len(R['parity']), 'gates pass')


if __name__ == '__main__':
    main()

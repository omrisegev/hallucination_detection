"""C12 (Step 503): global-threshold votes (A1), answer-level count (A2), votes on global telemetry values (A3).
Protocol, fixed before this run: PROTOCOL.md. python run.py -> RESULTS.json, run.log"""
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import rr_common as C  # noqa: E402
import answer_prev as A  # noqa: E402

_spec = importlib.util.spec_from_file_location('rr_c10_run', HERE.parent / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(_spec); sys.modules['rr_c10_run'] = R10; _spec.loader.exec_module(R10)
W = R10.W
E, S8, M, SC, K, S1 = C.E, C.S8, C.M, C.SC, C.K, C.S1
QS = (.5, .6, .7, .75, .8, .85, .9)


def c10_state(c, X, ab):
    """C10's oriented continuous columns, partition, s and GAP votes (same steps as R10.method_c10)."""
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k)
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, _ = R10.group_flips(Xo[:, idx], la, s)
            for col in idx[fl]:
                Xo[:, col] = -Xo[:, col]
                V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
    return s, g, Xo, V


def fit_from_votes(c, Xo, g, V):
    """C10's group layer and cross fit on given member votes. Returns ranking, flat posterior and fit."""
    groups = np.unique(g[g >= 0]); VG, XG, ag = [], [], None
    for k in groups:
        idx = np.flatnonzero(g == k)
        if 0 in idx: ag = len(VG)
        VG.append(np.where(V[:, idx].mean(1) > 0, 1., -1.)); xs = Xo[:, idx].mean(1); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    return dict(rank=XG @ W.lw(sp['psi'], sp['eta']), P=P, pi=pi, prev=float(sp['prevalence']), VG=VG, ag=ag,
                cross_w=np.round(W.lw(sp['psi'], sp['eta']), 3).tolist())


def votes_global(Xin, ab, q, absolute_votes):
    V = np.column_stack([A.quantile_votes(Xin[:, j], q) for j in range(Xin.shape[1])])
    for j in ab:
        V[:, j] = absolute_votes[j]
    return V


def flags(c, f, k):
    return E.topk_flags(f['rank'], c.off, np.rint(k).astype(int))


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep = c.keep.astype(bool); err = c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    def labelled(F, k=None):
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        return dict(flags_over_errors=float(kf[ka].sum() / tk[ka].sum()), label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic),
                    mae_k=float(np.abs(kf[ka] - tk[ka]).mean()), zero_flag_answers=float((kf[ka] == 0).mean()))

    s, g, Xo, Vgap = c10_state(c, X, ab)
    ref = R10.method_c10(c, X, ab, flip=True)
    f10 = fit_from_votes(c, Xo, g, Vgap)                         # parity: rebuilt C10 == orientation_c10 C10
    F10 = flags(c, f10, np.add.reduceat(f10['P'], off[:-1]))
    assert np.array_equal(f10['rank'], ref['rank']) and np.array_equal(F10, ref['F0']), f'parity {bench} {prm} {rep}'
    assert np.allclose(A.flat_posterior(f10['VG'], *(lambda sp: (sp['psi'], sp['eta']))(M.spectral_binary(f10['VG'], anchor=f10['ag'])), f10['pi']), f10['P'])
    absv = {j: np.where(ab[j], 1., -1.) for j in ab}
    signs = np.sign([np.corrcoef(Xo[:, j], X[:, j])[0, 1] for j in range(X.shape[1])])
    inputs = {'A': Xo}
    if bench == 'prmbench':
        cell = C.Cell(prm)
        assert [n[4:] for n in map(str, np.load(C.BUNDLE / f'INPUTS_{prm}.npz')['names34'][18:34])] == cell.names16
        Xg = Xo.copy(); Xg[:, 2:] = cell.G16 * signs[2:]
        inputs['G'] = Xg
    curve, fits = {}, {}
    for key, Xin in inputs.items():
        for q in QS:
            f = fit_from_votes(c, Xo, g, votes_global(Xin, ab, q, absv))
            kap = A.kappa_moments(f['VG'], off, f['ag'], min_lag=3)
            kflat = np.add.reduceat(f['P'], off[:-1]); kbb = A.bb_expected_count(f['P'], off, f['pi'], kap['kappa'])
            fits[(key, q)] = (f, kflat, kbb)
            Ff, Fb = flags(c, f, kflat), flags(c, f, kbb)
            curve[f'{key}|{q}'] = dict(prev=f['prev'], rho=kap['rho'], kappa=kap['kappa'], flag_rate=float(np.rint(kflat).sum() / off[-1]),
                                       diag_flat=dict(**S8.point(c, st(f['rank'], Ff)), **labelled(Ff)),
                                       diag_bb=dict(**S8.point(c, st(f['rank'], Fb)), **labelled(Fb)))
    chosen = {key: pick_q([curve[f'{key}|{q}']['prev'] for q in QS]) for key in inputs}
    F = {'AUTO+GAP': S8.gap_flags(c, S8.auto(E.channels(c, 'N16'), E.answer_z(c.arms[K.prm_arm(c)], off))[0]), 'C10_0': F10}
    score = {'AUTO+GAP': S8.auto(E.channels(c, 'N16'), E.answer_z(c.arms[K.prm_arm(c)], off))[0], 'C10_0': f10['rank']}
    for key, (flat_name, bb_name) in (('A', ('A1', 'A2')), ('G', ('A3flat', 'A3'))):
        if key in inputs and chosen[key] is not None:
            f, kflat, kbb = fits[(key, chosen[key])]
            F[flat_name], score[flat_name] = flags(c, f, kflat), f['rank']
            F[bb_name], score[bb_name] = flags(c, f, kbb), f['rank']
    stt = {a: st(score[a], fl) for a, fl in F.items()}
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    out = {a: dict(**S8.point(c, stt[a]), **labelled(F[a])) for a in F}
    for a, b in (('A1', 'C10_0'), ('A2', 'C10_0'), ('A2', 'A1'), ('A3flat', 'A1'), ('A3', 'A2'), ('A3', 'C10_0'), ('C10_0', 'AUTO+GAP')):
        if a in F and b in F:
            out[a][f'minus_{b}'] = S8.boot(c, stt[a], stt[b], Wa)['official']
    out['_curve'] = curve; out['_chosen_q'] = chosen
    out['_label'] = dict(true_prev=float(err[keep].mean()), clean_answers=float((tk[ka] == 0).mean()))
    out['_c10'] = dict(prev=f10['prev'], cross_w=f10['cross_w'])
    return out


def pick_q(prev, tol=.03, min_len=3):
    """PROTOCOL rule: longest run of >= 3 consecutive grid points with range <= tol (tie: smallest range); its middle."""
    best = None
    for i in range(len(prev)):
        for j in range(i + min_len, len(prev) + 1):
            r = max(prev[i:j]) - min(prev[i:j])
            if r <= tol and (best is None or (j - i, -r) > (best[1] - best[0], -best[2])):
                best = (i, j, r)
    if best is None:
        return None
    i, j, _ = best
    return QS[i + (j - i - 1) // 2]


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    res = {}
    for b, p, rep in cells:
        t = time.time(); r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(b, p, rep, f'{time.time() - t:.0f}s true_prev {r["_label"]["true_prev"]:.3f} C10 prev {r["_c10"]["prev"]:.3f} chosen {r["_chosen_q"]}', flush=True)
        for kq, v in r['_curve'].items():
            print(f"   {kq:7s} prev {v['prev']:.3f} rho {v['rho']:+.3f} flagrate {v['flag_rate']:.3f} | diag flat {v['diag_flat']['gap_prmscore']:.2f}"
                  f" fl/err {v['diag_flat']['flags_over_errors']:.2f} | bb {v['diag_bb']['gap_prmscore']:.2f} fl/err {v['diag_bb']['flags_over_errors']:.2f}"
                  f" mae {v['diag_flat']['mae_k']:.2f}->{v['diag_bb']['mae_k']:.2f}", flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"   {a:9s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} rho_k {o['label_rho_k']:.3f} mae {o['mae_k']:.2f}"
                  + ''.join(f"  -{k[6:]} {o[k]['delta']:+.2f}{np.round(o[k]['ci'], 2)}" for k in o if k.startswith('minus_')), flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

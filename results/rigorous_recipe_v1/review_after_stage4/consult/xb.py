"""Consult scratch: member orientation from the BETWEEN-group rank-one fit (Jaffe 2016: entries of the covariance
between members of different groups are rank one, Cov(x_i,x_j) ~ v_i v_j; within-group entries are masked like the
diagonal). Sign fixed by the PRM anchor (col 0). ONE change vs C4_0, same scope as C10 (members of groups >= 3).
Also XBall: same rule for every member j > 0 (all groups). Labels only score."""
import importlib.util, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.dont_write_bytecode = True
RR = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RR))
s_ = importlib.util.spec_from_file_location('rr_c10_run', RR / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(s_); sys.modules['rr_c10_run'] = R10; s_.loader.exec_module(R10)
C, W, E, S8, M, SC = R10.C, R10.W, R10.E, R10.S8, R10.M, R10.SC
REF = json.loads((RR / 'orientation_c10/RESULTS.json').read_text())


def rank_one_masked(S, mask, anchor=0, iters=2000):
    obs = mask & ~np.eye(len(S), dtype=bool)
    Mx = np.where(obs, S, 0.)
    w, V = np.linalg.eigh(Mx); u = V[:, -1] * np.sqrt(max(w[-1], 0.))
    for _ in range(iters):
        Mx = np.where(obs, S, np.outer(u, u)); w, V = np.linalg.eigh(Mx)
        un = V[:, -1] * np.sqrt(max(w[-1], 0.))
        if un @ u < 0: un = -un
        if np.max(np.abs(un - u)) < 1e-12: u = un; break
        u = un
    if u[anchor] < 0: u = -u
    return u


def method(c, X, ab, mode):
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    flips = []
    if mode in ('XB', 'XBall'):
        Sg = np.cov(Xo.T); mask = g[:, None] != g[None, :]
        vb = rank_one_masked(Sg, mask, anchor=0)
        for j in range(1, X.shape[1]):
            if g[j] < 0: continue
            size = int((g == g[j]).sum())
            if (mode == 'XB' and size >= 3) or mode == 'XBall':
                if vb[j] < 0 and j not in ab:
                    Xo[:, j] = -Xo[:, j]; V[:, j] = np.where(S8.gap_flags(c, Xo[:, j]), 1., -1.); flips.append(j)
                elif vb[j] < 0 and j in ab:
                    flips.append(-j)  # absolute vote: not flipped, recorded
    ag = None; VG, XG = [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k)
        Vk, Xk = V[:, idx], Xo[:, idx]
        if 0 in idx: ag = len(VG)
        vote = np.where(Vk.mean(1) > 0, 1., -1.); xs = Xk.mean(1)
        VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    lw = W.lw(sp['psi'], sp['eta']); rank = XG @ lw
    F0 = E.topk_flags(rank, off, np.rint(np.add.reduceat(P, off[:-1])).astype(int))
    return dict(rank=rank, F0=F0, prev=float(sp['prevalence']), flips=flips, Xo=Xo, g=g, lw=np.round(lw, 3).tolist())


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]; key = f'{bench}|{prm}|{rep}'

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    out, stt, Xos = {}, {}, {}
    r10 = R10.method_c10(c, X, ab, flip=True)
    stt['C10'] = st(r10['rank'], r10['F0'])
    out['C10'] = dict(**S8.point(c, stt['C10']), prev=r10['prev'])
    assert abs(out['C10']['gap_prmscore'] - REF[key]['C10_0']['gap_prmscore']) < 1e-9
    c10fl = sorted(sum([gi.get('flipped', []) for gi in r10['groups'].values()], []))
    for mode in ('C4', 'XB', 'XBall'):
        r = method(c, X, ab, mode); stt[mode] = st(r['rank'], r['F0']); Xos[mode] = r['Xo']
        kf = np.add.reduceat((r['F0'] & keep).astype(int), off[:-1])
        out[mode] = dict(**S8.point(c, stt[mode]), prev=r['prev'], fl_err=float(kf[ka].sum() / tk[ka].sum()), flips=r['flips'], lw=r['lw'])
    assert abs(out['C4']['gap_prmscore'] - REF[key]['C4_0']['gap_prmscore']) < 1e-9
    for mode in ('C4', 'XB', 'XBall'):
        out[mode]['minus_C10'] = S8.boot(c, stt[mode], stt['C10'], Wa)
    for mode in ('XB', 'XBall'):
        out[mode]['minus_C4'] = S8.boot(c, stt[mode], stt['C4'], Wa)
    # labelled: within-AUC of every member under C4 orientation (to see which XBall flips are right)
    lab = {}
    for j in sorted(set(abs(x) for x in out['XBall']['flips']) | set(c10fl)):
        wa = float(np.nanmean(E.per_answer_auc(err, Xos['C4'][:, j], off, wk)))
        lab[int(j)] = round(wa, 3)
    out['_c10_flips'] = c10fl; out['_label_withinAUC_C4orient'] = lab
    return out


if __name__ == '__main__':
    t0 = time.time(); res = {}
    for b, p, rep in [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]:
        r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(b, p, rep, 'C10 flips', r['_c10_flips'], 'labelled wAUC(C4 orient)', r['_label_withinAUC_C4orient'], flush=True)
        for nm in ('C10', 'C4', 'XB', 'XBall'):
            o = r[nm]; line = f"   {nm:6s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.4f} prev {o['prev']:.3f}"
            if 'fl_err' in o: line += f" fl/err {o['fl_err']:.2f} flips {o['flips']} lw {o['lw']}"
            for kk in ('minus_C10', 'minus_C4'):
                if kk in o: line += f"  {kk} {o[kk]['official']['delta']:+.2f}{np.round(o[kk]['official']['ci'], 2)} dAUC {o[kk]['auc']['delta']:+.4f}"
            print(line, flush=True)
    (OUT / 'xb_RESULTS.json').write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o)))
    print(f'{time.time() - t0:.0f}s')

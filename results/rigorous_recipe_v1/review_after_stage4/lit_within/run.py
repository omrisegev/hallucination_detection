"""Scratch: within-group Parisi (2014) rank-one weights instead of the equal mean, on C4 and C10 orientation.
In groups of >= 3 the continuous rank-one fit u (orientation_c10.group_flips) gives loadings; |u| / sum|u| replaces the
equal weights. Pairs keep equal weights (a 2x2 covariance identifies only the product of the two loadings).
Arms (one change vs their base; count = round(sum P), min k = 0 throughout):
  <B>.Us  group score = |u|-weighted mean, vote unchanged (majority of member GAP votes)
  <B>.U   group score AND vote |u|-weighted (vote = sign(sum |u_i| v_i): same rule on both sides)
with B = C4 (members oriented by corr with s) or C10 (members oriented by the rank-one fit).
Labelled diagnostic only: within-AUC, PRMScore, prevalence, flags per error."""
import importlib.util, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

RR = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(RR))
s_ = importlib.util.spec_from_file_location('rr_c10_run', RR / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(s_); sys.modules['rr_c10_run'] = R10; s_.loader.exec_module(R10)
C, W, E, S8, M, SC = R10.C, R10.W, R10.E, R10.S8, R10.M, R10.SC
REF = json.loads((RR / 'orientation_c10/RESULTS.json').read_text())


def method(c, X, ab, flip, wmode):
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    ag = None; VG, XG, ws = [], [], []
    for k in np.unique(g[g >= 0]):
        idx = np.flatnonzero(g == k); wt = np.ones(len(idx))
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, u = R10.group_flips(Xo[:, idx], la, s)
            if flip and fl.any():
                for col in idx[fl]:
                    Xo[:, col] = -Xo[:, col]
                    V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
            if wmode != 'EQ':
                wt = np.abs(u)
        wt = wt / wt.sum(); ws.append(np.round(wt, 3).tolist())
        Vk, Xk = V[:, idx], Xo[:, idx]
        if 0 in idx: ag = len(VG)
        vote = np.where((Vk @ wt if wmode == 'U' else Vk.mean(1)) > 0, 1., -1.)
        xs = Xk @ wt if wmode != 'EQ' else Xk.mean(1)
        VG.append(vote); XG.append((xs - xs.mean()) / xs.std())
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    F0 = E.topk_flags(rank, off, np.rint(np.add.reduceat(P, off[:-1])).astype(int))
    return dict(rank=rank, F0=F0, prev=float(sp['prevalence']), w=ws)


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]; key = f'{bench}|{prm}|{rep}'

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    out, stt = {}, {}
    for base, flip in (('C4', False), ('C10', True)):
        for wm in ('EQ', 'Us', 'U'):
            r = method(c, X, ab, flip, wm); nm = f'{base}.{wm}'; stt[nm] = st(r['rank'], r['F0'])
            kf = np.add.reduceat((r['F0'] & keep).astype(int), off[:-1])
            out[nm] = dict(**S8.point(c, stt[nm]), prev=r['prev'], fl_err=float(kf[ka].sum() / tk[ka].sum()), w=r['w'])
        ref = REF[key]['C4_0' if base == 'C4' else 'C10_0']['gap_prmscore']
        assert abs(out[f'{base}.EQ']['gap_prmscore'] - ref) < 1e-9, f'parity {base} {key}'
    for base in ('C4', 'C10'):
        for wm in ('Us', 'U'):
            out[f'{base}.{wm}']['minus_base'] = S8.boot(c, stt[f'{base}.{wm}'], stt[f'{base}.EQ'], Wa)
            out[f'{base}.{wm}']['minus_C10'] = S8.boot(c, stt[f'{base}.{wm}'], stt['C10.EQ'], Wa)
    out['C4.EQ']['minus_C10'] = S8.boot(c, stt['C4.EQ'], stt['C10.EQ'], Wa)
    return out


if __name__ == '__main__':
    t0 = time.time(); res = {}
    for b, p, rep in [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]:
        r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(b, p, rep, 'parity OK', flush=True)
        for nm, o in r.items():
            line = f"   {nm:7s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.4f} prev {o['prev']:.3f} fl/err {o['fl_err']:.2f}"
            for kk in ('minus_base', 'minus_C10'):
                if kk in o:
                    line += f"  {kk} {o[kk]['official']['delta']:+.2f}{np.round(o[kk]['official']['ci'], 2)} dAUC {o[kk]['auc']['delta']:+.4f}"
            print(line, flush=True)
    (OUT / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float)); print(f'{time.time() - t0:.0f}s')

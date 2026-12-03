"""LABEL-FREE exploration 14: (c) Rule C step filter AND / OR a GLOBAL sC answer gate (t = (1 - alpha) quantile of
pseudo-clean answer scores sA), jointly calibrated on the .01 x .01 grid (ties -> largest alpha, then largest beta).
OR = rescue: answers with no kept flag but sA > t get their first GAP flag."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L


def first_flag_mask(f, off):
    m = np.zeros(len(f), bool); p = L.pb_predict(f, off); ok = p >= 0; m[off[:-1][ok] + p[ok]] = True; return m


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    offp, offr = ps['off'], real['off']; f = ps['f']; sg = ps['sg']; sA = ps['sA']; isw = ps['kerr'] >= 0
    cl = np.arange(offp[-1]) < offp[ps['npair']]; ref = sg[cl & f]; refA = sA[~isw]
    ffp = first_flag_mask(f, offp)
    taus = [P3.qtau(ref, b) for b in P3.GRID]; tAs = [P3.qtau(refA, a) for a in P3.GRID]
    out = {}
    for mode in ('AND', 'OR'):
        M = np.zeros((101, 101))
        for i, tau in enumerate(taus):
            keep = f & (sg > tau); has = np.add.reduceat(keep.astype(int), offp[:-1]) > 0
            for j, tA in enumerate(tAs):
                oA = sA > tA
                fl = keep & L.expand(oA, offp) if mode == 'AND' else keep | (ffp & L.expand(oA & ~has, offp))
                M[i, j] = P3.pmetric(bench, fl, ps)
        mx = M.max(); cand = np.argwhere(M >= mx - 1e-12)
        j = cand[:, 1].max(); i = cand[cand[:, 1] == j, 0].max()
        b, a = float(P3.GRID[i]), float(P3.GRID[j])
        tau, tA = taus[i], tAs[j]; keep = real['f0'] & (real['sg'] > tau); has = np.add.reduceat(keep.astype(int), offr[:-1]) > 0
        oA = real['sC'] > tA
        fl = keep & L.expand(oA, offr) if mode == 'AND' else keep | (first_flag_mask(real['f0'], offr) & L.expand(oA & ~has, offr))
        pC = L.pb_predict(real['flagsC'], offr); p = L.pb_predict(fl, offr)
        out[mode] = dict(beta=b, alpha=a, pmax=round(float(mx), 4), noop_alpha_pmax=round(float(M[i, 100 if mode == 'AND' else 0]), 4),
                         real_zero=round(P3.zero_share(fl, offr), 4), closed=int(np.sum((p < 0) & (pC >= 0))), opened=int(np.sum((p >= 0) & (pC < 0))),
                         moved=int(np.sum((p != pC) & (p >= 0) & (pC >= 0))))
        print(bench, mode, out[mode], flush=True)
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E14_C_FINE.json', 'w'), indent=1)

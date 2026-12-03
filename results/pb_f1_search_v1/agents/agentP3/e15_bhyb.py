"""LABEL-FREE exploration 15: (b) hybrids. open iff agg_{t in f0} sg_t > t_agg (t_agg = (1 - b) quantile of agg over
pseudo-clean answers; b by max pseudo-metric, ties -> largest b); flags = (Rule C kept flags | first GAP flag) in open
answers (location = head 1's earliest GAP flag; PRMB keeps Rule C's step filter). agg in {max, mean, top2}."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L


def first_flag_mask(f, off):
    m = np.zeros(len(f), bool); p = L.pb_predict(f, off); ok = p >= 0; m[off[:-1][ok] + p[ok]] = True; return m


def agg(sg, f, off, how):
    out = np.full(len(off) - 1, -np.inf)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        v = np.sort(sg[a:b][f[a:b]])[::-1]
        if len(v): out[j] = v[0] if how == 'max' else (v.mean() if how == 'mean' else v[:2].mean())
    return out


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    offp, offr = ps['off'], real['off']; f = ps['f']; sg = ps['sg']; isw = ps['kerr'] >= 0
    cl = np.arange(offp[-1]) < offp[ps['npair']]; tC = P3.qtau(sg[cl & f], .51 if bench == 'processbench' else .46)
    base_p = (f & (sg > tC)) | first_flag_mask(f, offp); base_r = (real['f0'] & (real['sg'] > tC)) | first_flag_mask(real['f0'], offr)
    pC = L.pb_predict(real['flagsC'], offr); out = {}
    for how in ('max', 'mean', 'top2'):
        Ap = agg(sg, f, offp, how); Ar = agg(real['sg'], real['f0'], offr, how)
        cv = [P3.pmetric(bench, base_p & L.expand(Ap > P3.qtau(Ap[~isw], b), offp), ps) for b in P3.GRID]
        b, m = P3.pick(cv); t = P3.qtau(Ap[~isw], b); fl = base_r & L.expand(Ar > t, offr); p = L.pb_predict(fl, offr)
        out[how] = dict(beta=b, pmax=round(m, 3), real_open=round(float(np.mean(p >= 0)), 4), flags=int(fl.sum()),
                        closed_vs_C=int(np.sum((p < 0) & (pC >= 0))), opened_vs_C=int(np.sum((p >= 0) & (pC < 0))),
                        moved_vs_C=int(np.sum((p != pC) & (p >= 0) & (pC >= 0))))
        print(bench, how, out[how], flush=True)
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E15_BHYB.json', 'w'), indent=1)

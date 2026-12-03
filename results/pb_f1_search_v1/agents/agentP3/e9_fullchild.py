"""LABEL-FREE check 9: location behaviour on FULL synthetic children (known corrupted step k, steps after k present),
scored with the frozen pipeline (agentS2 pseudo.prefix_pool + pipeline, prefix = whole answer). Rule C vs INTER, with
the taus each gets from the prefix pseudo-benchmark. Restricted to children whose parent (real dev answer) has no GAP
flag before k (P1's contamination guard). Only the synthetic k is used; no gold label."""
import sys, json, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L, D, RA, PS = P3.L, P3.D, P3.RA, P3.PS


def calib(bench, fp, sg, ps, cl_row):
    ref = sg[cl_row & fp]
    cv = [P3.pmetric(bench, fp & (sg > P3.qtau(ref, b)), ps) for b in P3.GRID]
    b, m = P3.pick(cv); return P3.qtau(ref, b)


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; cl_row = np.arange(offp[-1]) < offp[npair]; sgp = ps['sg']
    tC = calib(bench, ps['f'], sgp, ps, cl_row); tI = calib(bench, ps['f'] & L.gap_flags(sgp, offp), sgp, ps, cl_row)
    split = json.load(open(P3.WDIR / 'inputs' / 'SPLIT.json'))
    B = P3.load_dev(bench, draws=10); Cd = B['Cd']; first_flag = L.pb_predict(B['f0'], Cd.off)
    sg_sign = 1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.
    out = {}
    for V in ('V3', 'V4'):
        P = D.load_pool(P3.WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd); assert drop == 0
        pj = RA.parent_index(P, Cd); n = np.diff(P.off)
        items = [(P, j, int(n[j]) - 1) for j in range(P.n)]
        Pf = PS.prefix_pool(items, bench); r = PS.pipeline(Pf, B)
        sg = sg_sign * r['sg']; f = r['f']; off = Pf.off
        flC = f & (sg > tC); flI = f & L.gap_flags(sg, off) & (sg > tI)
        k = P.k; ok = (k >= 1) & (first_flag[pj] >= k)
        res = {}
        for nm, fl in (('C', flC), ('INTER', flI)):
            p = L.pb_predict(fl, off)
            res[nm] = dict(hit=round(float(np.mean(p[ok] == k[ok])), 4), early=round(float(np.mean((p[ok] >= 0) & (p[ok] < k[ok]))), 4),
                           late=round(float(np.mean(p[ok] > k[ok])), 4), closed=round(float(np.mean(p[ok] < 0)), 4))
        res['n'] = int(ok.sum())
        out[V] = res; print(bench, V, res, flush=True)
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E9_FULLCHILD.json', 'w'), indent=1)

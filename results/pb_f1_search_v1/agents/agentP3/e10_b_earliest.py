"""LABEL-FREE exploration 10: (b) open/close = max of head 2 over head-1 GAP candidates > tau (Rule C's decision), location
= head 1's earliest GAP flag; flags = Rule C kept flags + the earliest GAP flag of each open answer ('B1LOC').
tau: Rule C's procedure re-run on this rule (beta by max prefix pseudo-metric) and Rule C's own tau.
Checks: prefix pseudo-metric (both taus) and the guarded full-child location hit (same as e9)."""
import sys, json, pickle, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L, D, RA, PS = P3.L, P3.D, P3.RA, P3.PS


def first_flag_mask(f, off):
    m = np.zeros(len(f), bool); p = L.pb_predict(f, off); ok = p >= 0; m[off[:-1][ok] + p[ok]] = True; return m


def b1loc(f, sg, off, tau):
    keep = f & (sg > tau); op = np.add.reduceat(keep.astype(int), off[:-1]) > 0
    return keep | (first_flag_mask(f, off) & L.expand(op, off))


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; cl_row = np.arange(offp[-1]) < offp[npair]; sgp = ps['sg']; ref = sgp[cl_row & ps['f']]
    cv = [P3.pmetric(bench, b1loc(ps['f'], sgp, offp, P3.qtau(ref, b)), ps) for b in P3.GRID]
    b, m = P3.pick(cv); tB = P3.qtau(ref, b); tC = P3.qtau(ref, .51 if bench == 'processbench' else .46)
    flr = b1loc(real['f0'], real['sg'], real['off'], tB); flrC = b1loc(real['f0'], real['sg'], real['off'], tC)
    pC = L.pb_predict(real['flagsC'], real['off'])
    out = dict(own_beta=b, own_pmax=round(m, 3), pmetric_at_tauC=round(P3.pmetric(bench, b1loc(ps['f'], sgp, offp, tC), ps), 3),
               real_zero_own=round(P3.zero_share(flr, real['off']), 4), pred_same_as_C_own=round(float(np.mean(L.pb_predict(flr, real['off']) == pC)), 4),
               pred_same_as_C_tauC=round(float(np.mean(L.pb_predict(flrC, real['off']) == pC)), 4), flags_own=int(flr.sum()), flagsC=int(real['flagsC'].sum()))
    # full children (guarded), as e9
    split = json.load(open(P3.WDIR / 'inputs' / 'SPLIT.json'))
    B = P3.load_dev(bench, draws=10); Cd = B['Cd']; ff = L.pb_predict(B['f0'], Cd.off)
    sgs = 1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.
    for V in ('V3', 'V4'):
        P = D.load_pool(P3.WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, _ = RA.aligned(P, Cd)
        pj = RA.parent_index(P, Cd); n = np.diff(P.off); Pf = PS.prefix_pool([(P, j, int(n[j]) - 1) for j in range(P.n)], bench)
        r = PS.pipeline(Pf, B); sg = sgs * r['sg']; f = r['f']; k = P.k; ok = (k >= 1) & (ff[pj] >= k)
        for nm, fl in (('C', f & (sg > tC)), ('B1LOC_own', b1loc(f, sg, Pf.off, tB)), ('B1LOC_tauC', b1loc(f, sg, Pf.off, tC))):
            p = L.pb_predict(fl, Pf.off)
            out[f'full_{V}_{nm}'] = dict(hit=round(float(np.mean(p[ok] == k[ok])), 4), early=round(float(np.mean((p[ok] >= 0) & (p[ok] < k[ok]))), 4),
                                         late=round(float(np.mean(p[ok] > k[ok])), 4), closed=round(float(np.mean(p[ok] < 0)), 4))
    R[bench] = out; print(bench, json.dumps(out), flush=True)
json.dump(R, open(f'{P3.OUT}/E10_B1LOC.json', 'w'), indent=1)

"""LABEL-FREE exploration 17: IB family with the open/close aggregator varied. open iff agg_{t in f0} sg_t > t_agg
(t_agg = (1 - b) quantile of agg over pseudo-clean answers, b by max pseudo-metric, ties -> largest b);
flags = (INTER kept flags | first GAP flag) in open answers. agg in {max, mean, top2}."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
import rules as RU
from e15_bhyb import agg
L = P3.L
LF = json.load(open(f'{P3.OUT}/RULES_P3_LABELFREE.json')); R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    tI = LF[bench]['V1']['tau']; isw = ps['kerr'] >= 0
    def base(f0, sg, off): return (f0 & L.gap_flags(sg, off) & (sg > tI)) | RU.first_flag_mask(f0, off)
    bp, br = base(ps['f'], ps['sg'], ps['off']), base(real['f0'], real['sg'], real['off'])
    pC = L.pb_predict(np.load(f'{P3.OUT}/RULES_P3_{bench}.npz')['flagsC'], real['off']); out = {}
    for how in ('max', 'mean', 'top2'):
        Ap = agg(ps['sg'], ps['f'], ps['off'], how); Ar = agg(real['sg'], real['f0'], real['off'], how)
        cv = [P3.pmetric(bench, bp & L.expand(Ap > P3.qtau(Ap[~isw], b), ps['off']), ps) for b in P3.GRID]
        b, m = P3.pick(cv); t = P3.qtau(Ap[~isw], b); fl = br & L.expand(Ar > t, real['off']); p = L.pb_predict(fl, real['off'])
        out[how] = dict(beta=b, t=round(float(t), 4), pmax=round(m, 3), real_zero=round(P3.zero_share(fl, real['off']), 4), flags=int(fl.sum()),
                        closed_vs_C=int(np.sum((p < 0) & (pC >= 0))), opened_vs_C=int(np.sum((p >= 0) & (pC < 0))), moved_vs_C=int(np.sum((p != pC) & (p >= 0) & (pC >= 0))))
        print(bench, how, out[how], flush=True)
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E17_IBAGG.json', 'w'), indent=1)

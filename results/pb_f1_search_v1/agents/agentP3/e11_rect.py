"""LABEL-FREE exploration 11: rectangle-shaped fusion of the two heads at GAP flags: keep iff sg > tau_g AND s0 > tau_0
(AND) or sg > tau_g OR s0 > tau_0 (OR); both taus as (1 - b) quantiles over the f0-flagged pseudo-clean steps; 2-D grid."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L
G2 = np.round(np.arange(0, 1.0001, .02), 2)
R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    offp = ps['off']; f = ps['f']; cl = np.arange(offp[-1]) < offp[ps['npair']]
    rg = ps['sg'][cl & f]; r0 = ps['s'][cl & f]
    out = {}
    for mode in ('AND', 'OR'):
        best = (-1, None)
        for bg in G2:
            tg = P3.qtau(rg, bg)
            for b0 in G2:
                t0 = P3.qtau(r0, b0)
                k = (ps['sg'] > tg) & (ps['s'] > t0) if mode == 'AND' else (ps['sg'] > tg) | (ps['s'] > t0)
                v = P3.pmetric(bench, f & k, ps)
                if v > best[0] + 1e-12: best = (v, (float(bg), float(b0)))
        out[mode] = dict(pmax=round(best[0], 3), betas=best[1])
        print(bench, mode, out[mode], flush=True)
    R[bench] = out
json.dump(R, open(f'{P3.OUT}/E11_RECT.json', 'w'), indent=1)

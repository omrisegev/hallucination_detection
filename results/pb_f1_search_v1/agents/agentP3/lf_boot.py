"""LABEL-FREE supplement: stability of the pseudo-chosen parameters (Rule C beta, V1 beta, V3 b) over 50 bootstrap draws
of the pseudo pairs, clustered by parent answer (seed 7). Candidate sets are precomputed once (same rules as rules.py)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
import rules as RU
L = P3.L
LF = json.load(open(f'{P3.OUT}/RULES_P3_LABELFREE.json')); R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); ps = Z['ps']; npair = ps['npair']
    off, sg, f = ps['off'], ps['sg'], ps['f']; I = RU.inter_cand(f, sg, off); mp = RU.mean_over_flags(sg, f, off)
    tI0 = LF[bench]['V1']['tauI']; kI0 = I & (sg > tI0); base3 = kI0 | RU.first_flag_mask(f, off)
    ug, gi = np.unique(ps['parent'][:npair], return_inverse=True); rng = np.random.default_rng(7)
    out = dict(C=[], V1=[], V3=[]); rows_of = [np.arange(off[i], off[i + 1]) for i in range(2 * npair)]
    for d in range(50):
        pk = np.concatenate([np.flatnonzero(gi == g) for g in rng.integers(0, len(ug), len(ug))]); idx = np.r_[pk, pk + npair]
        crow = np.concatenate([rows_of[i] for i in pk])
        for nm, cand in (('C', f), ('V1', I)):
            ref = sg[crow][cand[crow]]
            cv = [P3.pmetric(bench, cand & (sg > P3.qtau(ref, b)), ps, idx) for b in P3.GRID]; out[nm].append(P3.pick(cv)[0])
        ref = mp[pk]
        cv = [P3.pmetric(bench, base3 & L.expand(mp > P3.qtau(ref, b), off), ps, idx) for b in P3.GRID]; out['V3'].append(P3.pick(cv)[0])
    R[bench] = {k: dict(q025=float(np.quantile(v, .025)), median=float(np.median(v)), q975=float(np.quantile(v, .975))) for k, v in out.items()}
    print(bench, json.dumps(R[bench]), flush=True)
json.dump(R, open(f'{P3.OUT}/LF_PARAM_BOOT.json', 'w'), indent=1)

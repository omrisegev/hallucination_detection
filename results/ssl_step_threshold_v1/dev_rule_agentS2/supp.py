"""Supplement. (1) LABEL-FREE: group bootstrap (by parent question group) of the pseudo-chosen beta of rule C and alpha of
rule A, 200 draws. (2) LABEL-USING, post-evaluation: Bonferroni (3 variants) 98.33% CIs for C and A; C vs a matched
random flag-removal control (same per-benchmark kept share of GAP flags, 50 seeds). Rules unchanged."""
import sys, json, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2')
from common import load_dev, RA, L
import pseudo as PS
OUT = f'{WS}/agentS2/out'; PIHAT = {'processbench': .580, 'prmbench': .704}
R = {}
for bench in ('processbench', 'prmbench'):
    B = load_dev(bench, draws=2000); Cd, f0, sC, bd, gid = B['Cd'], B['f0'], B['sC'], B['bd'], B['gid']
    key = 'F1' if bench == 'processbench' else 'PRMScore'
    Z = np.load(f'{OUT}/RULES_{bench}.npz')
    kerr, plen, sg, fl, sA = Z['pseudo_kerr'], Z['pseudo_len'], Z['pseudo_sg'], Z['pseudo_flags'], Z['pseudo_sA']
    isw = kerr >= 0; npair = int((~isw).sum()); off = np.r_[0, np.cumsum(plen)].astype(np.int64)
    sub = PS.subset_of(np.r_[Z['pseudo_parent']])
    pos = {u: j for j, u in enumerate(Cd.uids)}; grp = np.array([Cd.group[pos[u]] for u in Z['pseudo_parent'][:npair]])
    ug, gi = np.unique(grp, return_inverse=True); rng = np.random.default_rng(7)
    nC = np.diff(Cd.off); edges = np.quantile(nC, [.2, .4, .6, .8]); stP = PS.strata(plen, edges)
    betas, alphas = [], []
    for d in range(200):
        pick = np.concatenate([np.flatnonzero(gi == g) for g in rng.integers(0, len(ug), len(ug))])
        idx = np.r_[pick, pick + npair]; offm = np.r_[0, np.cumsum(plen[idx])].astype(np.int64)
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx]); fr, sgr = fl[rows], sg[rows]
        crow = np.concatenate([np.arange(off[i], off[i + 1]) for i in pick]); ref = sg[crow][fl[crow]]
        cv = [PS.pseudo_metric(bench, fr & (sgr > (-np.inf if b >= 1 else (np.max(ref) if b <= 0 else np.quantile(ref, 1 - b)))),
                               offm, kerr[idx], sub[idx]) for b in Z['alphas']]
        cv = np.array(cv); betas.append(Z['alphas'][np.flatnonzero(cv >= cv.max() - 1e-12)].max())
        cva = []
        for a in Z['alphas'][::2]:
            t = PS.strat_thresholds(sA[idx][~isw[idx]], stP[idx][~isw[idx]], a, 5); op = sA[idx] > t[stP[idx]]
            cva.append(PS.pseudo_metric(bench, fr & L.expand(op, offm), offm, kerr[idx], sub[idx]))
        cva = np.array(cva); alphas.append(Z['alphas'][::2][np.flatnonzero(cva >= cva.max() - 1e-12)].max())
    R[bench] = dict(beta_C_boot=dict(q025=float(np.quantile(betas, .025)), median=float(np.median(betas)), q975=float(np.quantile(betas, .975))),
                    alpha_A_boot=dict(q025=float(np.quantile(alphas, .025)), median=float(np.median(alphas)), q975=float(np.quantile(alphas, .975))))
    # LABEL-USING
    ex = lambda op: f0 & L.expand(op, Cd.off)
    refs = {'no_gate': f0, 'ref_pihat_sC': ex(RA.gate_open(sC, PIHAT[bench]))}
    M = {k: RA.score_flags(Cd, v, bd.W, gid) for k, v in refs.items()}
    for nm, fla in (('C', Z['flagsC']), ('A', ex(Z['openA']))):
        m = RA.score_flags(Cd, fla, bd.W, gid)
        R[bench][f'bonferroni_9833_{nm}'] = {ref: [float(np.quantile(m['_boot'][key][1:] - M[ref]['_boot'][key][1:], q)) for q in (.00833, .99167)] for ref in refs}
    keep = Z['flagsC'].sum() / f0.sum(); idxf = np.flatnonzero(f0); vals = []
    for s in range(50):
        r = np.random.default_rng(100 + s); kf = np.zeros_like(f0); kf[r.choice(idxf, int(round(keep * len(idxf))), replace=False)] = True
        vals.append(RA.score_flags(Cd, kf)[key])
    R[bench]['random_flag_removal_same_share'] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)), max=float(np.max(vals)))
    print(bench, json.dumps(RA.rnd(R[bench], 3)))
json.dump(RA.rnd(R, 4), open(f'{OUT}/SUPP.json', 'w'), indent=1)

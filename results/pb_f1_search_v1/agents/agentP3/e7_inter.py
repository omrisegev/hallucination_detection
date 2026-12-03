"""LABEL-FREE exploration 7: dissect the two-head GAP-agreement candidate set ('inter') on the pseudo-benchmark:
pseudo err/clean parts, V3 vs V4 families, keepB pairs, group-bootstrap of the pseudo difference vs Rule C; and the
real-dev change pattern vs Rule C (same / later / earlier / closed / opened)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L


def parts(bench, fl, ps, idx):
    """pseudo err-acc (exact hit of k on pseudo-wrong) and clean-acc (0 flags on pseudo-clean), micro."""
    off = ps['off']; pred = L.pb_predict(fl, off); k = ps['kerr']
    w = np.intersect1d(idx, np.flatnonzero(k >= 0)); c = np.intersect1d(idx, np.flatnonzero(k < 0))
    return round(float(np.mean(pred[w] == k[w])), 4), round(float(np.mean(pred[c] == -1)), 4)


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; cl_row = np.arange(offp[-1]) < offp[npair]; sg = ps['sg']
    fg_p = L.gap_flags(sg, offp); fg_r = L.gap_flags(real['sg'], real['off'])
    cands = {'C': (ps['f'], real['f0']), 'inter': (ps['f'] & fg_p, real['f0'] & fg_r)}
    fam = ps['fam']; allidx = np.arange(2 * npair)
    out = {}
    for nm, (fp, fr) in cands.items():
        ref = sg[cl_row & fp]
        cv = [P3.pmetric(bench, fp & (sg > P3.qtau(ref, b)), ps) for b in P3.GRID]
        b, m = P3.pick(cv); tau = P3.qtau(ref, b); flp = fp & (sg > tau); flr = fr & (real['sg'] > tau)
        o = dict(beta=b, tau=float(tau), pmax=m, parts_all=parts(bench, flp, ps, allidx))
        for V in ('V3', 'V4'):
            idx = np.flatnonzero(fam == V); o[f'pm_{V}'] = round(P3.pmetric(bench, flp, ps, idx), 3); o[f'parts_{V}'] = parts(bench, flp, ps, idx)
        idx = np.flatnonzero(ps['keepB']); o['pm_keepB'] = round(P3.pmetric(bench, flp, ps, idx), 3); o['parts_keepB'] = parts(bench, flp, ps, idx)
        o['_flp'] = flp; o['_flr'] = flr; out[nm] = o
        print(bench, nm, {k: v for k, v in o.items() if not k.startswith('_')})
    # group bootstrap (parent question group, label-free) of pseudo(inter) - pseudo(C) at the fixed chosen taus
    grp = np.array([str(g) for g in np.r_[ps['parent'], ps['parent']]])
    pos = {u: j for j, u in enumerate(real['uids'])}
    ug, gi = np.unique(ps['parent'][:npair], return_inverse=True)   # parent answer as the cluster (pairs of one parent)
    rng = np.random.default_rng(11); d = []
    for _ in range(200):
        pk = np.concatenate([np.flatnonzero(gi == g) for g in rng.integers(0, len(ug), len(ug))])
        idx = np.r_[pk, pk + npair]
        d.append(P3.pmetric(bench, out['inter']['_flp'], ps, idx) - P3.pmetric(bench, out['C']['_flp'], ps, idx))
    d = np.array(d); print('  boot pseudo diff inter - C (parent clusters, 200): mean %.3f  2.5%% %.3f  97.5%% %.3f' % (d.mean(), *np.percentile(d, [2.5, 97.5])))
    # real change pattern vs Rule C
    pC = L.pb_predict(real['flagsC'], real['off']); pI = L.pb_predict(out['inter']['_flr'], real['off'])
    pat = dict(same=int(np.sum(pI == pC)), later=int(np.sum((pI > pC) & (pC >= 0))), earlier=int(np.sum((pI < pC) & (pI >= 0))),
               closed=int(np.sum((pI < 0) & (pC >= 0))), opened=int(np.sum((pI >= 0) & (pC < 0))))
    fC, fI = real['flagsC'], out['inter']['_flr']
    print('  real change pattern vs C:', pat, ' flags C %d inter %d (inter only %d, C only %d)' % (fC.sum(), fI.sum(), (fI & ~fC).sum(), (fC & ~fI).sum()))
    R[bench] = dict(C={k: v for k, v in out['C'].items() if not k.startswith('_')}, inter={k: v for k, v in out['inter'].items() if not k.startswith('_')},
                    boot_pseudo_diff=dict(mean=float(d.mean()), ci=np.percentile(d, [2.5, 97.5]).tolist()), real_pattern=pat)
json.dump(P3.RA.rnd(R, 4), open(f'{P3.OUT}/E7_INTER.json', 'w'), indent=1)

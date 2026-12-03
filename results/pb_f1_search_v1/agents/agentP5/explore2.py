"""LABEL-FREE round 2 (agentP5): level + jump inputs under L-SML and C4.U-style weights; extra pseudo diagnostics;
label-free group bootstrap of the pseudo-metric maximum vs the reference head 2 (beta re-chosen per draw)."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L
from explore import Pools, zfit
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def designs2(c):
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; ref = [g @ AM.Wg for g in G]; sgn = 1. if np.corrcoef(ref[0], s0)[0, 1] >= 0 else -1.
    yield 'ref', [sgn * x for x in ref], dict(groups=AM.gmeta['groups'])
    for nm, kw in (('c4u_median16', dict(vote='median')), ('parisi_sml16', dict(vote='median', cross='sml'))):
        h = P.C4UHead(G[0], Cd.off, s0, **kw); yield nm, [h(g) for g in G], h.info()
    Jd = {}
    for jn, jf in (('jm', P.jump_mean), ('jp', P.jump_prev), ('jr', P.jump_record)):
        J = [jf(g, o) for g, (_, _, _, o) in zip(G, S)]; rj = P.RG1(J[0]); Jd[jn] = [rj(j) for j in J]
    for combo in (('jm',), ('jp',), ('jr',), ('jm', 'jp')):
        X = [np.column_stack([G[i]] + [Jd[j][i] for j in combo]) for i in range(3)]
        tag = '+'.join(combo); m = X[0].shape[1]
        h = P.LinHead(X[0], s0); yield f'lsml_lvl+{tag}_{m}', [h(x) for x in X], dict(groups=h.meta['groups'], W=np.round(h.W, 3).tolist())
        if combo in (('jm',), ('jp',)):
            for nm, kw in (('c4u_median', dict(vote='median')), ('c4u_gap', dict(vote='gap')), ('parisi_sml', dict(vote='median', cross='sml'))):
                h = P.C4UHead(X[0], Cd.off, s0, **kw); yield f'{nm}_lvl+{tag}_{m}', [h(x) for x in X], h.info()


def diag(c, sgP, tau, keepB):
    off, kerr, sub, npair, f = c['off'], c['kerr'], c['sub'], c['npair'], c['f']
    fl = f & (sgP > tau); pred = P.first_flag(fl, off)
    out = {}
    for nm, msk in (('all', np.ones(npair, bool)), ('V3', c['fam'] == 'V3'), ('V4', c['fam'] == 'V4'), ('keepB', keepB)):
        m2 = np.r_[msk, msk]
        ea = float(np.mean(pred[npair:][msk] == kerr[npair:][msk])); ca = float(np.mean(pred[:npair][msk] == -1))
        o2 = np.r_[0, np.cumsum(np.diff(off)[m2])].astype(np.int64)
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(m2)])
        pm = P.pmetric(c['bench'], fl[rows], o2, kerr[m2], sub[m2])
        out[nm] = dict(err_acc=round(100 * ea, 2), clean_acc=round(100 * ca, 2), metric=round(pm, 3), n_pairs=int(msk.sum()))
    return out


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}; Cd = c['Cd']
        pos = {u: j for j, u in enumerate(Cd.uids)}
        pj = np.array([pos[u] for u in c['Pc'].uids]); ff = L.pb_predict(c['f0'], Cd.off); keepB = ff[pj] > c['kk']
        names, sgPs, rows = [], [], {}
        for nm, (a, b, d), info in designs2(c):
            out, fl = P.labelfree_eval(c, a, b, d); out.pop('curve')
            out['diag'] = diag(c, np.r_[b, d], out['tau'], keepB); out['info'] = info
            # real, label-free: prediction changes vs Rule C flags
            Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz'); prC = L.pb_predict(Z['flagsC'], Cd.off); pr = L.pb_predict(fl, Cd.off)
            out['real_pred_changed_vs_ruleC'] = float(np.mean(pr != prC)); out['real_open_changed_vs_ruleC'] = float(np.mean((pr >= 0) != (prC >= 0)))
            R[bench][nm] = out; names.append(nm); sgPs.append(np.r_[b, d])
            dg = out['diag']
            print(f"{bench[:4]} {nm:26s} beta {out['beta']:.2f} pmax {out['pseudo_max']:6.2f} pair {out['paired_sep_k']:.3f} "
                  f"V4 {out['paired_sep_k_V4']:.3f} | ea/ca all {dg['all']['err_acc']:5.1f}/{dg['all']['clean_acc']:5.1f} "
                  f"keepB m {dg['keepB']['metric']:6.2f} ea/ca {dg['keepB']['err_acc']:5.1f}/{dg['keepB']['clean_acc']:5.1f} "
                  f"V3 m {dg['V3']['metric']:6.2f} V4 m {dg['V4']['metric']:6.2f} | zero {out['real_zero_flag_share']:.3f} chg {out['real_pred_changed_vs_ruleC']:.3f} t={time.time() - t0:.0f}s", flush=True)
        if NBOOT:
            M, Bt = P.boot_fast(c, sgPs, NBOOT)
            for q, nm in enumerate(names):
                d = M[:, q] - M[:, 0]
                R[bench][nm]['boot'] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                            p_le0=float(np.mean(d <= 0)), beta_q=[float(np.quantile(Bt[:, q], x)) for x in (.025, .5, .975)])
                print(f"   boot {nm:26s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}] P(d<=0) {np.mean(d <= 0):.2f} "
                      f"beta {np.quantile(Bt[:, q], .025):.2f}-{np.quantile(Bt[:, q], .975):.2f}", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(P.RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r2.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

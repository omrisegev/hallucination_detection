"""LABEL-FREE round 6 (agentP5): weight-only heads on the 16 dataset-RankGauss channels (same inputs as Rule C)."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, RA
from explore import Pools


def heads(c):
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; sgn = 1. if np.corrcoef(G[0] @ AM.Wg, s0)[0, 1] >= 0 else -1.
    yield 'ref', [sgn * (g @ AM.Wg) for g in G], {}
    for nm, kw in (('parisi_sml16', dict(cross='sml')),
                   ('parisi_rank1_16', dict(cross='rank1')),
                   ('lsmlw_sml_std16', dict(within='lsml', cross='sml')),
                   ('parisi_sml_unstd16', dict(cross='sml', std_groups=False)),
                   ('equalw_sml16', dict(within='equal', cross='sml')),
                   ('parisi_sml_regroup16', dict(cross='sml', regroup=True))):
        h = P.C4UHead(G[0], Cd.off, s0, vote='median', **kw)
        Weff = np.zeros(16)
        for idx, wt, gs_, lw in zip(h.groups, h.wts, h.gs, h.lw): Weff[idx] += h.sign * lw * wt / gs_ * h.sgn[idx] / h.sd[idx]
        yield nm, [h(g) for g in G], dict(groups=[list(map(int, g)) for g in h.groups], lw=np.round(h.lw, 3).tolist(),
                                         W_eff_norm=np.round(Weff / np.abs(Weff).sum(), 3).tolist())


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}
        pos_local = np.arange(c['off'][-1]) - np.repeat(c['off'][:-1], np.diff(c['off']))
        c2 = dict(c); c2['f'] = c['f'] & (pos_local > 0)
        names, sgPs = [], []
        Wref = c['AM'].Wg / np.abs(c['AM'].Wg).sum()
        print(bench, 'ref W_norm', np.round(Wref, 3).tolist())
        for nm, sc, info in heads(c):
            out, fl = P.labelfree_eval(c, sc[0], sc[1], sc[2]); out.pop('curve'); out['info'] = info
            b = P.FastPseudo(c2, np.r_[sc[1], sc[2]]).choose(); out['no_step0_pmax'] = b[2]
            R[bench][nm] = out; names.append(nm); sgPs.append(np.r_[sc[1], sc[2]])
            print(f"{bench[:4]} {nm:22s} b {out['beta']:.2f} pmax {out['pseudo_max']:6.2f} nos0 {b[2]:6.2f} pair {out['paired_sep_k']:.3f} "
                  f"aucK|cl {out['auc_childk_vs_flagged_clean']:.3f} zero {out['real_zero_flag_share']:.3f} r_sg0 {out['corr_with_sg0']:.3f} "
                  f"W {info.get('W_eff_norm', '')}", flush=True)
        M, _ = P.boot_fast(c, sgPs, 100, seed=19)
        for q, nm in enumerate(names):
            d = M[:, q] - M[:, 0]
            R[bench][nm]['boot'] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))])
            print(f"   boot {nm:22s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}]", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r6_weights.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

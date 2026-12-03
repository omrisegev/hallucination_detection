"""LABEL-FREE round 7 (agentP5): finalists. As-is pseudo-metric + bootstrap, step-0-excluded ('level field') pseudo-metric
+ bootstrap, paired separation, post-k, real first-flag position distribution (label-free)."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, RA
from explore import Pools
from explore3 import full_children, postk
from explore4 import first_pos_dist

POS_EDGES = np.array([0, 1, 2, 3, 4, 5, 7, 10, 15])


def heads(c, FC):
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets + [(r, Pv.act, Pv.pos, Pv.off) for _, Pv, r, _ in FC]
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; sgn = 1. if np.corrcoef(G[0] @ AM.Wg, s0)[0, 1] >= 0 else -1.
    yield 'ref', [sgn * (g @ AM.Wg) for g in G]
    for nm, kw in (('parisi_sml16', dict(cross='sml')), ('lsmlw_sml_std16', dict(within='lsml', cross='sml')),
                   ('parisi_sml_regroup16', dict(cross='sml', regroup=True))):
        h = P.C4UHead(G[0], Cd.off, s0, vote='median', **kw); yield nm, [h(g) for g in G]
    st = [P.pos_bins(p, POS_EDGES) for _, _, p, _ in S]; nS = len(POS_EDGES) + 1
    rgp = P.RGc(c['raw'], Cd.act, st[0], nS); Gp = [rgp(r, a, s) for (r, a, _, _), s in zip(S, st)]
    h = P.LinHead(Gp[0], s0); yield 'posrg_lsml16', [h(g) for g in Gp]
    for nm, kw in (('posrg_parisi_sml16', dict(cross='sml')), ('posrg_parisi_sml_regroup16', dict(cross='sml', regroup=True))):
        h = P.C4UHead(Gp[0], Cd.off, s0, vote='median', **kw); yield nm, [h(g) for g in Gp]
    J = [P.jump_mean(g, o) for g, (_, _, _, o) in zip(G, S)]; rj = P.RG1(J[0]); Jg = [rj(j) for j in J]
    X = [np.column_stack([g, j]) for g, j in zip(G, Jg)]
    h = P.C4UHead(X[0], Cd.off, s0, vote='gap'); yield 'c4u_gap_lvl+j00', [h(x) for x in X]


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}; Cd = c['Cd']; FC = full_children(c); n = c['n']
        pos_local = np.arange(c['off'][-1]) - np.repeat(c['off'][:-1], np.diff(c['off']))
        c2 = dict(c); c2['f'] = c['f'] & (pos_local > 0)
        Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz'); prC = L.pb_predict(Z['flagsC'], Cd.off)
        names, sgPs = [], []
        for nm, sc in heads(c, FC):
            out, fl = P.labelfree_eval(c, sc[0], sc[1], sc[2]); out.pop('curve')
            b = P.FastPseudo(c2, np.r_[sc[1], sc[2]]).choose(); out['no_step0'] = dict(beta=b[0], pmax=b[2])
            out['postk'] = postk(c, FC, sc[3:], sc[0]); pr = L.pb_predict(fl, Cd.off); out['first_pos'] = first_pos_dist(pr, n)
            out['real_pred_changed_vs_ruleC'] = float(np.mean(pr != prC)); out['real_open_changed_vs_ruleC'] = float(np.mean((pr >= 0) != (prC >= 0)))
            R[bench][nm] = out; names.append(nm); sgPs.append(np.r_[sc[1], sc[2]])
            fp = out['first_pos']; pk = out['postk']
            print(f"{bench[:4]} {nm:27s} b {out['beta']:.2f} pmax {out['pseudo_max']:6.2f} nos0 {b[2]:6.2f} pair {out['paired_sep_k']:.3f} "
                  f"V3 {out['paired_sep_k_V3']:.3f} V4 {out['paired_sep_k_V4']:.3f} | at0 {fp['at0']:.3f} open {fp['open']:.3f} "
                  f"chg {out['real_pred_changed_vs_ruleC']:.3f} opchg {out['real_open_changed_vs_ruleC']:.3f} | aft V3 {pk['V3']['after_k']:+.2f} V4 {pk['V4']['after_k']:+.2f}", flush=True)
        for tag, cc, seed in (('boot', c, 23), ('boot_no_step0', c2, 29)):
            M, Bt = P.boot_fast(cc, sgPs, 200, seed=seed)
            for q, nm in enumerate(names):
                d = M[:, q] - M[:, 0]
                R[bench][nm][tag] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                         p_le0=float(np.mean(d <= 0)), beta_ci=[float(np.quantile(Bt[:, q], .025)), float(np.quantile(Bt[:, q], .975))])
                print(f"   {tag:14s} {nm:27s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}] P(d<=0) {np.mean(d <= 0):.3f}", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r7_finalists.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

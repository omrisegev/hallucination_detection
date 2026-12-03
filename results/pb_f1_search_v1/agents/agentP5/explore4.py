"""LABEL-FREE round 4 (agentP5): step-0 convention of the jump inputs (J_0 = 0 / J_0 = G_0 / shrunk running mean /
regression imputation), real first-flag position distribution vs Rule C (label-free), bootstrap vs ref."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, RA
from explore import Pools
from explore2 import diag
from explore3 import full_children, postk
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def heads(c, FC):
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets + [(r, Pv.act, Pv.pos, Pv.off) for _, Pv, r, _ in FC]
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; sgn = 1. if np.corrcoef(G[0] @ AM.Wg, s0)[0, 1] >= 0 else -1.
    yield 'ref', [sgn * (g @ AM.Wg) for g in G]
    h = P.C4UHead(G[0], Cd.off, s0, vote='median', cross='sml'); yield 'parisi_sml16', [h(g) for g in G]
    Jraw = {'j00': [P.jump_mean(g, o) for g, (_, _, _, o) in zip(G, S)],
            'j0G': [P.jump_mean_prior(g, o) for g, (_, _, _, o) in zip(G, S)],
            'jshr': [P.jump_mean_shrunk(g, o) for g, (_, _, _, o) in zip(G, S)]}
    imp = P.ImputeJ0(G[0], Jraw['j00'][0], Cd.off)
    Jraw['jimp'] = [imp(g, j, o) for g, j, (_, _, _, o) in zip(G, Jraw['j00'], S)]
    for jn, J in Jraw.items():
        rj = P.RG1(J[0]); Jg = [rj(j) for j in J]
        X = [np.column_stack([g, j]) for g, j in zip(G, Jg)]
        h = P.LinHead(X[0], s0); yield f'lsml_lvl+{jn}', [h(x) for x in X]
        h = P.C4UHead(X[0], Cd.off, s0, vote='gap'); yield f'c4u_gap_lvl+{jn}', [h(x) for x in X]
        h = P.C4UHead(X[0], Cd.off, s0, vote='median', cross='sml'); yield f'parisi_sml_lvl+{jn}', [h(x) for x in X]


def first_pos_dist(pr, n):
    o = pr >= 0
    return dict(open=round(float(o.mean()), 4), at0=round(float(np.mean(pr == 0)), 4), at1=round(float(np.mean(pr == 1)), 4),
                at2=round(float(np.mean(pr == 2)), 4), ge3=round(float(np.mean(pr >= 3)), 4),
                rel_mean_open=round(float(np.mean(pr[o] / np.maximum(n[o] - 1, 1))), 4))


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}; Cd = c['Cd']; FC = full_children(c); n = c['n']
        pos = {u: j for j, u in enumerate(Cd.uids)}
        pj = np.array([pos[u] for u in c['Pc'].uids]); ff = L.pb_predict(c['f0'], Cd.off); keepB = ff[pj] > c['kk']
        Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz'); prC = L.pb_predict(Z['flagsC'], Cd.off)
        R[bench]['_ruleC_first_pos'] = first_pos_dist(prC, n); R[bench]['_gap_first_pos'] = first_pos_dist(ff, n)
        print(bench, 'RuleC', R[bench]['_ruleC_first_pos'], 'GAP', R[bench]['_gap_first_pos'])
        names, sgPs = [], []
        for nm, sc in heads(c, FC):
            out, fl = P.labelfree_eval(c, sc[0], sc[1], sc[2]); out.pop('curve')
            out['diag'] = diag(c, np.r_[sc[1], sc[2]], out['tau'], keepB); out['postk'] = postk(c, FC, sc[3:], sc[0])
            pr = L.pb_predict(fl, Cd.off); out['first_pos'] = first_pos_dist(pr, n)
            # step-0 survival among GAP flags at step 0 (real, label-free)
            i0 = Cd.off[:-1]; out['real_step0_flag_keep'] = float(fl[i0][c['f0'][i0]].mean())
            R[bench][nm] = out; names.append(nm); sgPs.append(np.r_[sc[1], sc[2]])
            fp = out['first_pos']; pk = out['postk']
            print(f"{bench[:4]} {nm:24s} b {out['beta']:.2f} pmax {out['pseudo_max']:6.2f} keepB {out['diag']['keepB']['metric']:6.2f} "
                  f"| open {fp['open']:.3f} at0 {fp['at0']:.3f} at1 {fp['at1']:.3f} at2 {fp['at2']:.3f} ge3 {fp['ge3']:.3f} "
                  f"step0keep {out['real_step0_flag_keep']:.3f} | postk aft V3 {pk['V3']['after_k']:+.2f} V4 {pk['V4']['after_k']:+.2f}", flush=True)
        if NBOOT:
            M, Bt = P.boot_fast(c, sgPs, NBOOT, seed=13)
            for q, nm in enumerate(names):
                d = M[:, q] - M[:, 0]
                R[bench][nm]['boot'] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))], p_le0=float(np.mean(d <= 0)))
                print(f"   boot {nm:24s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}] P(d<=0) {np.mean(d <= 0):.2f}", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r4.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

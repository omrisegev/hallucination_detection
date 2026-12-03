"""LABEL-FREE round 3 (agentP5): refine the level+jump heads; Jaffe fit sanity; post-k behaviour on FULL child answers
(child vs parent at the same steps after the corrupted step k); real-data label-free shifts vs Rule C."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, D, RA, WDIR
from explore import Pools
from explore2 import diag
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def full_children(c):
    """Full dev V3/V4 children (aligned with their parents), raw readout (realized_z as stored: full-answer z)."""
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json')); out = []
    for V in ('V3', 'V4'):
        Pv = D.load_pool(WDIR, c['bench'], V, split); Pv = Pv.subset(Pv.side == 'dev'); Pv, drop = RA.aligned(Pv, c['Cd'])
        out.append((V, Pv, D.readout(Pv), RA.parent_index(Pv, c['Cd'])))
    return out


def heads(c, FC):
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets + [(r, Pv.act, Pv.pos, Pv.off) for _, Pv, r, _ in FC]
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; sgn = 1. if np.corrcoef(G[0] @ AM.Wg, s0)[0, 1] >= 0 else -1.
    yield 'ref', [sgn * (g @ AM.Wg) for g in G], {}
    h = P.C4UHead(G[0], Cd.off, s0, vote='gap'); yield 'c4u_gap16', [h(g) for g in G], h.info()
    h = P.C4UHead(G[0], Cd.off, s0, vote='median', cross='sml'); yield 'parisi_sml16', [h(g) for g in G], h.info()
    Jd = {}
    for jn, jf in (('jm', P.jump_mean), ('jp', P.jump_prev)):
        J = [jf(g, o) for g, (_, _, _, o) in zip(G, S)]; rj = P.RG1(J[0]); Jd[jn] = [rj(j) for j in J]
    for combo in (('jm',), ('jm', 'jp')):
        X = [np.column_stack([G[i]] + [Jd[j][i] for j in combo]) for i in range(len(S))]
        tag = '+'.join(combo); m = X[0].shape[1]
        h = P.LinHead(X[0], s0); yield f'lsml_lvl+{tag}_{m}', [h(x) for x in X], dict(groups=h.meta['groups'])
        for nm, kw in (('c4u_gap', dict(vote='gap')), ('c4u_median', dict(vote='median')), ('parisi_sml', dict(vote='median', cross='sml'))):
            h = P.C4UHead(X[0], Cd.off, s0, **kw); yield f'{nm}_lvl+{tag}_{m}', [h(x) for x in X], h.info()


def postk(c, FC, sc_full, sg_real):
    """Mean over full child answers of mean_{t > k} (sg_child_t - sg_parent_t) / sd(sg_real), and the share > 0;
    plus the same at t = k (full answers)."""
    out = {}; Cd = c['Cd']
    for (V, Pv, _, pj), sv in zip(FC, sc_full):
        d_after, d_at = [], []
        for j in range(Pv.n):
            k = int(Pv.k[j]); a, b = Pv.off[j], Pv.off[j + 1]; pa = Cd.off[pj[j]]
            if k < 0: continue
            d_at.append(sv[a + k] - sg_real[pa + k])
            if b - a > k + 1: d_after.append(np.mean(sv[a + k + 1:b] - sg_real[pa + k + 1:pa + (b - a)]))
        sd = sg_real.std(); d_after = np.array(d_after) / sd; d_at = np.array(d_at) / sd
        out[V] = dict(at_k=round(float(d_at.mean()), 4), at_k_pos=round(float(np.mean(d_at > 0)), 4),
                      after_k=round(float(d_after.mean()), 4), after_k_pos=round(float(np.mean(d_after > 0)), 4), n_after=len(d_after))
    return out


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}; Cd = c['Cd']; FC = full_children(c)
        pos = {u: j for j, u in enumerate(Cd.uids)}
        pj = np.array([pos[u] for u in c['Pc'].uids]); ff = L.pb_predict(c['f0'], Cd.off); keepB = ff[pj] > c['kk']
        Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz'); prC = L.pb_predict(Z['flagsC'], Cd.off)
        names, sgPs = [], []
        for nm, sc, info in heads(c, FC):
            out, fl = P.labelfree_eval(c, sc[0], sc[1], sc[2]); out.pop('curve')
            out['diag'] = diag(c, np.r_[sc[1], sc[2]], out['tau'], keepB); out['info'] = info
            out['postk'] = postk(c, FC, sc[3:], sc[0])
            pr = L.pb_predict(fl, Cd.off); both = (pr >= 0) & (prC >= 0)
            out['real'] = dict(pred_changed=float(np.mean(pr != prC)), open_changed=float(np.mean((pr >= 0) != (prC >= 0))),
                               first_flag_shift_mean=float(np.mean(pr[both] - prC[both])), open_share=float(np.mean(pr >= 0)))
            R[bench][nm] = out; names.append(nm); sgPs.append(np.r_[sc[1], sc[2]])
            pk = out['postk']; inf = out['info']
            jf = f" prev {inf['prevalence']:.3f} lw {inf['lw']}" if 'prevalence' in inf else ''
            print(f"{bench[:4]} {nm:24s} b {out['beta']:.2f} pmax {out['pseudo_max']:6.2f} pair {out['paired_sep_k']:.3f} "
                  f"keepB {out['diag']['keepB']['metric']:6.2f} | postk V3 at {pk['V3']['at_k']:+.2f} aft {pk['V3']['after_k']:+.2f} "
                  f"V4 at {pk['V4']['at_k']:+.2f} aft {pk['V4']['after_k']:+.2f} | zero {out['real_zero_flag_share']:.3f} "
                  f"shift {out['real']['first_flag_shift_mean']:+.2f}{jf}", flush=True)
        if NBOOT:
            M, Bt = P.boot_fast(c, sgPs, NBOOT, seed=11)
            for q, nm in enumerate(names):
                d = M[:, q] - M[:, 0]
                R[bench][nm]['boot'] = dict(diff_mean=float(d.mean()), diff_ci=[float(np.quantile(d, .025)), float(np.quantile(d, .975))],
                                            p_le0=float(np.mean(d <= 0)), beta_q=[float(np.quantile(Bt[:, q], x)) for x in (.025, .5, .975)])
                print(f"   boot {nm:24s} d {d.mean():+.2f} [{np.quantile(d, .025):+.2f}, {np.quantile(d, .975):+.2f}] P(d<=0) {np.mean(d <= 0):.2f}", flush=True)
        print('time', round(time.time() - t0), flush=True)
    json.dump(RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_r3.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

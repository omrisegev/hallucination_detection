"""LABEL-FREE (agentP5): compute the 3 frozen head-2 variants on the real dev answers of both benchmarks, re-derive tau
with the frozen Rule-C pseudo-benchmark procedure, and write out/FLAGS_<bench>.npz + out/FROZEN_PARAMS.json.
Labels are stripped from the pool before anything is computed (p5lib.build)."""
import sys, json, hashlib, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L, RA
from explore import Pools

VARIANTS = ('V1_regroup_parisi_sml', 'V2_parisi_sml', 'V3_c4u_levels_jumps')


def variant_scores(c):
    """Returns {name: (sg_real, sg_parent_prefixes, sg_child_prefixes), 'ref': ...}; heads fitted on the real pool."""
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets
    rg = P.RGc(c['raw'], Cd.act); G = [rg(r, a) for r, a, _, _ in S]
    AM = c['AM']; sgn = 1. if np.corrcoef(G[0] @ AM.Wg, s0)[0, 1] >= 0 else -1.
    out = {'ref': [sgn * (g @ AM.Wg) for g in G]}; info = {}
    h = P.C4UHead(G[0], Cd.off, s0, vote='median', cross='sml', regroup=True)
    out['V1_regroup_parisi_sml'] = [h(g) for g in G]; info['V1_regroup_parisi_sml'] = head_info(h)
    h = P.C4UHead(G[0], Cd.off, s0, vote='median', cross='sml')
    out['V2_parisi_sml'] = [h(g) for g in G]; info['V2_parisi_sml'] = head_info(h)
    J = [P.jump_mean(g, o) for g, (_, _, _, o) in zip(G, S)]; rj = P.RG1(J[0]); Jg = [rj(j) for j in J]
    X = [np.column_stack([g, j]) for g, j in zip(G, Jg)]
    h = P.C4UHead(X[0], Cd.off, s0, vote='gap', cross='jaffe')
    out['V3_c4u_levels_jumps'] = [h(x) for x in X]; info['V3_c4u_levels_jumps'] = head_info(h)
    return out, info


def head_info(h):
    d = h.info(); d['c4_sign'] = h.sgn.astype(int).tolist(); d['final_sign'] = h.sign; d['group_sd'] = np.round(h.gs, 6).tolist()
    return d


def sha(a):
    return hashlib.sha256(np.packbits(np.asarray(a, bool)).tobytes()).hexdigest()


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); Cd = c['Cd']; f0 = c['f0']
        sc, info = variant_scores(c)
        Z = np.load(f'{P.WS}/agentS2/out/RULES_{bench}.npz')
        res = {}; flags = {}
        for nm in ('ref',) + VARIANTS:
            a, b, d = sc[nm]
            fp = P.FastPseudo(c, np.r_[b, d]); beta, tau, pmax, _ = fp.choose()
            be2, tau2, cv2 = P.choose_tau(bench, np.r_[b, d], c['f'], c['off'], c['kerr'], c['sub'], c['npair'])   # frozen path
            assert be2 == beta and abs(tau2 - tau) < 1e-12 and abs(cv2.max() - pmax) < 1e-9
            fl = f0 & (a > tau); flags[nm] = fl
            nfl = np.add.reduceat(fl.astype(int), Cd.off[:-1])
            res[nm] = dict(beta=beta, tau=tau, pseudo_max=pmax, real_zero_flag_share=float(np.mean(nfl == 0)),
                           real_flag_keep_share=float(fl.sum() / f0.sum()), flags_sha256=sha(fl),
                           corr_sg_with_ruleC_sg=float(np.corrcoef(a, sc['ref'][0])[0, 1]))
            if nm != 'ref': res[nm]['head'] = info[nm]
        assert np.array_equal(flags['ref'], Z['flagsC']), 'reference head does not reproduce Rule C flags'
        res['ref']['equals_ruleC_flagsC'] = True
        np.savez_compressed(f'{P.WS}/agentP5/out/FLAGS_{bench}.npz', uids=Cd.uids, **{k: v for k, v in flags.items() if k != 'ref'},
                            **{f'sg_{k}': v[0] for k, v in sc.items() if k != 'ref'})
        R[bench] = res
        for nm, v in res.items():
            print(bench, nm, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != 'head'}, flush=True)
    R['seconds'] = time.time() - t0
    json.dump(RA.rnd(R, 6), open(f'{P.WS}/agentP5/out/FROZEN_PARAMS.json', 'w'), indent=1, default=str)
    for bench in ('processbench', 'prmbench'):
        print(bench, 'FLAGS npz sha256', hashlib.sha256(open(f'{P.WS}/agentP5/out/FLAGS_{bench}.npz', 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()

"""LABEL-FREE exploration of head-2 constructions (agentP5). Every design: fitted on the real dev pool (no labels),
applied to the real dev steps and to the parent / child prefixes of the matched-prefix pseudo-benchmark; tau by the
frozen Rule-C procedure; quality = pseudo-metric + child-vs-parent separation at k. Labels are stripped (p5lib.build)."""
import sys, json, time, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP5')
import p5lib as P
from p5lib import L

ROUND = sys.argv[1] if len(sys.argv) > 1 else 'r1'


def zfit(x):
    m, s = x.mean(), x.std(); return lambda y: (y - m) / s


def lsml_linear_groups(X, groups):
    """lsml_linear with a supplied partition (frozen L-SML via L.lsml(groups=...)); returns W with s == X @ W."""
    s, d = L.lsml(X, None, groups)
    W = np.zeros(X.shape[1]); cw = np.asarray(d['cross_weights'], float)
    for g, (idx, w) in enumerate(d['group_weights']):
        W[np.asarray(idx, int)] += cw[g] * np.asarray(w, float)
    if np.corrcoef(X @ W, s)[0, 1] < 0: W = -W
    assert np.abs(X @ W - s).max() / max(np.abs(s).max(), 1e-12) < 1e-8
    return W


class Pools:
    """The three step sets: real dev, parent prefixes, child prefixes (raw, act, pos, off)."""

    def __init__(self, c):
        Cd, Pc, Pw = c['Cd'], c['Pc'], c['Pw']
        self.sets = [(c['raw'], Cd.act, Cd.pos, Cd.off), (c['rawc'], Pc.act, Pc.pos, Pc.off), (c['raww'], Pw.act, Pw.pos, Pw.off)]


def designs(c, round_):
    """Yield (name, family, sg_real, sgc, sgw, info). All heads fitted on the real dev pool only."""
    Cd, s0 = c['Cd'], c['s0']; S = Pools(c).sets
    rg = P.RGc(c['raw'], Cd.act)
    G = [rg(r, a) for r, a, _, _ in S]                      # dataset RankGauss (current normalization)
    AM = c['AM']
    ref = [g @ AM.Wg for g in G]
    sgn = 1. if np.corrcoef(ref[0], s0)[0, 1] >= 0 else -1.
    ref = [sgn * x for x in ref]
    yield 'ref', 'reference', ref[0], ref[1], ref[2], dict(groups=AM.gmeta['groups'])
    lin = P.LinHead(G[0], s0); assert np.allclose(lin(G[0]), ref[0])
    if round_ == 'r1':
        # ---------------- W: weights on the same G
        for nm, kw in (('c4u_median', dict(vote='median')), ('c4u_gap', dict(vote='gap')),
                       ('parisi_within_equal_cross', dict(vote='median', cross='equal')),
                       ('lsml_within_jaffe_cross', dict(vote='median', within='lsml'))):
            h = P.C4UHead(G[0], Cd.off, s0, **kw)
            yield nm, 'weights', h(G[0]), h(G[1]), h(G[2]), h.info()
        h = P.C4UHead(G[0], Cd.off, s0, vote='median', cross='equal', groups=[np.arange(16)])
        yield 'parisi_one_group', 'weights', h(G[0]), h(G[1]), h(G[2]), h.info()
        # ---------------- N: normalization
        npos = int(Cd.pos.max())
        for nm, edges in (('pos_rg_abs', np.array([0, 1, 2, 3, 4, 5, 7, 10, 15])),):
            st = [P.pos_bins(p, edges) for _, _, p, _ in S]; nS = len(edges) + 1
            cnt = np.bincount(st[0], minlength=nS)
            rgp = P.RGc(c['raw'], Cd.act, st[0], nS); Gp = [rgp(r, a, s) for (r, a, _, _), s in zip(S, st)]
            h = P.LinHead(Gp[0], s0)
            yield nm, 'normalization', h(Gp[0]), h(Gp[1]), h(Gp[2]), dict(bin_counts=cnt.tolist(), groups=h.meta['groups'], W=np.round(h.W, 3).tolist())
        nC = np.diff(Cd.off); edges = np.quantile(nC, [.2, .4, .6, .8])
        st = [np.repeat(np.searchsorted(edges, np.diff(o)), np.diff(o)) for _, _, _, o in S]
        rgl = P.RGc(c['raw'], Cd.act, st[0], 5); Gl = [rgl(r, a, s) for (r, a, _, _), s in zip(S, st)]
        h = P.LinHead(Gl[0], s0)
        yield 'len_rg_quintile', 'normalization', h(Gl[0]), h(Gl[1]), h(Gl[2]), dict(groups=h.meta['groups'], W=np.round(h.W, 3).tolist())
        st = [np.minimum((5 * p / np.maximum(np.repeat(np.diff(o), np.diff(o)) - 1, 1)).astype(int), 4) for _, _, p, o in S]
        rgr = P.RGc(c['raw'], Cd.act, st[0], 5); Gr = [rgr(r, a, s) for (r, a, _, _), s in zip(S, st)]
        h = P.LinHead(Gr[0], s0)
        yield 'relpos_rg_5', 'normalization', h(Gr[0]), h(Gr[1]), h(Gr[2]), dict(groups=h.meta['groups'])
        # ---------------- E: extra inputs from the same channels
        for jn, jf in (('jumpmean', P.jump_mean), ('jumpprev', P.jump_prev)):
            J = [jf(g, o) for g, (_, _, _, o) in zip(G, S)]
            rj = P.RG1(J[0]); Jg = [rj(j) for j in J]
            X = [np.column_stack([g, j]) for g, j in zip(G, Jg)]
            h = P.LinHead(X[0], s0)
            yield f'lvl+{jn}_32', 'extra', h(X[0]), h(X[1]), h(X[2]), dict(groups=h.meta['groups'], W=np.round(h.W, 3).tolist())
            hj = P.LinHead(Jg[0], s0); zl = zfit(ref[0]); zj = zfit(hj(Jg[0]))
            sc = [zl(r) + zj(hj(j)) for r, j in zip(ref, Jg)]
            yield f'sum_lvl_{jn}', 'extra', sc[0], sc[1], sc[2], dict(groups_jump=hj.meta['groups'])
            yield f'{jn}_only', 'extra', hj(Jg[0]), hj(Jg[1]), hj(Jg[2]), dict(groups_jump=hj.meta['groups'])
        rm = [P.run_max(x, o) for x, (_, _, _, o) in zip(ref, S)]
        yield 'runmax_sg', 'extra', rm[0], rm[1], rm[2], {}
        # sg jump of the reference score itself: sg_t + (sg_t - mean sg_<t)
        js = [P.jump_mean(x[:, None], o)[:, 0] for x, (_, _, _, o) in zip(ref, S)]
        zj = zfit(js[0]); zl = zfit(ref[0])
        sc = [zl(r) + zj(j) for r, j in zip(ref, js)]
        yield 'sg_plus_sgjump', 'extra', sc[0], sc[1], sc[2], {}
        # ---------------- V: view splits
        ht = P.LinHead(G[0][:, :11], s0); hs = P.LinHead(G[0][:, 11:], s0)
        zt = zfit(ht(G[0][:, :11])); zs = zfit(hs(G[0][:, 11:]))
        T = [zt(ht(g[:, :11])) for g in G]; Sx = [zs(hs(g[:, 11:])) for g in G]
        yield 'view_sum', 'view', T[0] + Sx[0], T[1] + Sx[1], T[2] + Sx[2], dict(g_tok=ht.meta['groups'], g_step=hs.meta['groups'])
        yield 'view_min', 'view', np.minimum(T[0], Sx[0]), np.minimum(T[1], Sx[1]), np.minimum(T[2], Sx[2]), {}
        yield 'tok_only', 'view', T[0], T[1], T[2], {}
        yield 'step_only', 'view', Sx[0], Sx[1], Sx[2], {}
        gt = [list(g) for g in ht.meta['groups']]; gs = [[i + 11 for i in g] for g in hs.meta['groups']]
        lab = np.zeros(16, int)
        for q, g in enumerate(gt + gs): lab[g] = q
        W = lsml_linear_groups(G[0], lab); sg_ = 1. if np.corrcoef(G[0] @ W, s0)[0, 1] >= 0 else -1.
        yield 'view_constrained_lsml', 'view', sg_ * G[0] @ W, sg_ * G[1] @ W, sg_ * G[2] @ W, dict(groups=(gt + gs))


def main():
    t0 = time.time(); R = {}
    for bench in ('processbench', 'prmbench'):
        c = P.build(bench); R[bench] = {}
        rows = []
        for nm, fam, a, b, d, info in designs(c, ROUND):
            out, fl = P.labelfree_eval(c, a, b, d)
            out.pop('curve'); out['info'] = info; out['family'] = fam
            R[bench][nm] = out
            rows.append(nm)
            print(f"{bench[:4]} {nm:28s} beta {out['beta']:.2f} tau {out['tau']:6.3f} pmax {out['pseudo_max']:6.2f} "
                  f"pair {out['paired_sep_k']:.3f} (V3 {out['paired_sep_k_V3']:.3f} V4 {out['paired_sep_k_V4']:.3f}) "
                  f"aucK|cl {out['auc_childk_vs_flagged_clean']:.3f} zero {out['real_zero_flag_share']:.3f} "
                  f"keep {out['real_keep_share']:.3f} r_sg0 {out['corr_with_sg0']:.3f}  t={time.time() - t0:.0f}s", flush=True)
    json.dump(P.RA.rnd(R, 5), open(f'{P.WS}/agentP5/out/EXPLORE_{ROUND}.json', 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()

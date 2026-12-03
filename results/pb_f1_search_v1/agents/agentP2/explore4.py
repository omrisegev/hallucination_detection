"""LABEL-FREE exploration 4.
(a) Is the PB-subset tau shift (olympiad higher) a level effect or the prefix location artifact? Per-subset pseudo
    optimum of the answer-level criterion HM(pseudo-wrong open, pseudo-clean closed) (no location), and of the
    official-style criterion restricted to short prefixes (own length <= 4).
(b) Hysteresis on FULL synthetic children (V3/V4 dev children scored by agentS2 pseudo.pipeline, i.e. the frozen
    pipeline): open iff max sg over the child's GAP flags > tau_hi (Rule C tau); predict the earliest GAP flag with
    sg > tau_lo; synthetic exact hit = prediction == k. Also restricted to children whose parent has no GAP flag before k.
No gold label is read."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP2')
import p2lib as P
import fam as F

TAUS = np.round(np.arange(-1, 6.0001, .05), 2)
TAU_C = {'processbench': 1.40236, 'prmbench': 2.03531}


def part_a(bench, Q, E):
    npair = Q['npair']; out = {}
    if bench != 'processbench': return out
    for s in P.L.SUBSETS:
        c = np.flatnonzero(Q['sub'][:npair] == s); w = c + npair
        short = Q['plen'][:npair][c - 0] <= 4
        ans_lvl, off_short = [], []
        for t in TAUS:
            fl = Q['f'] & (Q['sg'] > t); op = F.any_by_answer(fl, Q['off']); pred = E.predict(fl)
            a = 100 * op[w].mean(); b = 100 * (~op[c]).mean(); ans_lvl.append(2 * a * b / (a + b) if a + b else 0)
            cs, ws = c[short], w[short]
            ea = 100 * np.mean(pred[ws] == Q['kerr'][ws]); ca = 100 * np.mean(pred[cs] == -1)
            off_short.append(2 * ea * ca / (ea + ca) if ea + ca else 0)
        ans_lvl, off_short = np.array(ans_lvl), np.array(off_short)
        out[s] = dict(answer_level_opt=float(TAUS[np.argmax(ans_lvl)]), answer_level_flat1=[float(TAUS[ans_lvl >= ans_lvl.max() - 1].min()), float(TAUS[ans_lvl >= ans_lvl.max() - 1].max())],
                      short_prefix_opt=float(TAUS[np.argmax(off_short)]), n_short=int(short.sum()))
    # same for all subsets pooled
    return out


def part_b(bench):
    X = P.build(bench, check=False)
    B, Cd, R = X['B'], X['Cd'], X['R']
    split = json.load(open(P.WDIR / 'inputs' / 'SPLIT.json'))
    rows = []
    for V in ('V3', 'V4'):
        Pv = P.D.load_pool(P.WDIR, bench, V, split); Pv = Pv.subset(Pv.side == 'dev'); Pv, drop = P.RA.aligned(Pv, Cd)
        assert drop == 0
        keep = Pv.k >= 1; Pv = Pv.subset(keep)
        r = P.PS.pipeline(Pv, B); pj = P.RA.parent_index(Pv, Cd)
        rows.append((V, Pv, r, pj))
    res = {}
    tau_hi = TAU_C[bench]
    for V, Pv, r, pj in rows + [('all', None, None, None)]:
        if V == 'all':
            off = np.r_[0, np.cumsum(np.r_[np.diff(rows[0][1].off), np.diff(rows[1][1].off)])].astype(np.int64)
            f = np.r_[rows[0][2]['f'], rows[1][2]['f']]; sg = X['sg_sign'] * np.r_[rows[0][2]['sg'], rows[1][2]['sg']]
            k = np.r_[rows[0][1].k, rows[1][1].k]; pj = np.r_[rows[0][3], rows[1][3]]
        else:
            off = Pv.off; f = r['f']; sg = X['sg_sign'] * r['sg']; k = Pv.k
        op = F.any_by_answer(f & (sg > tau_hi), off)
        # parent has no GAP flag before k (label-free filter)
        pf = R['f']; poff = R['off']
        quiet = np.array([not pf[poff[p]:poff[p] + kk].any() for p, kk in zip(pj, k)])
        curve, curve_q = [], []
        E_ = F.Pseudo.__new__(F.Pseudo); E_.off = off; E_.na = len(off) - 1; E_.ans = np.repeat(np.arange(E_.na), np.diff(off))
        grid = np.r_[-np.inf, TAUS[TAUS < tau_hi], tau_hi]          # last point = Rule C (tau_lo = tau_hi)
        for tl in grid:
            fl = f & (sg > tl) & np.repeat(op, np.diff(off)); pred = E_.predict(fl)
            hit = pred == k
            curve.append(100 * hit.mean()); curve_q.append(100 * hit[quiet].mean())
        curve, curve_q = np.array(curve), np.array(curve_q)
        res[V] = dict(n=int(len(k)), open_share=float(op.mean()), quiet_share=float(quiet.mean()),
                      hit_ruleC=float(curve[-1]), hit_gap_all_open=float(curve[0]),
                      best_tau_lo=float(grid[np.argmax(curve)]), best_hit=float(curve.max()),
                      quiet_hit_ruleC=float(curve_q[-1]), quiet_best_tau_lo=float(grid[np.argmax(curve_q)]), quiet_best_hit=float(curve_q.max()),
                      curve_every_half={str(t): round(float(v), 2) for t, v in zip(grid, curve) if (not np.isfinite(t)) or abs(t * 2 - round(t * 2)) < 1e-9 or t == tau_hi})
    return res


def main():
    RES = {}
    for bench in ('processbench', 'prmbench'):
        X = pickle.load(open(f'{P.OUT}/DATA_{bench}.pkl', 'rb')); Q = X['Q']; E = F.Pseudo(Q, bench)
        a = part_a(bench, Q, E); b = part_b(bench)
        RES[bench] = dict(subset_level_vs_location=a, hysteresis_full_children=b)
        print(bench, json.dumps(P.RA.rnd(RES[bench], 3), indent=None), flush=True)
    json.dump(P.RA.rnd(RES, 4), open(f'{P.OUT}/EXPLORE4.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

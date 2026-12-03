"""LABEL-FREE exploration 3: (b) answer-level aggregation of head 2 over GAP candidates and (c) AND / OR with the sC
answer gate, all calibrated on the pseudo-benchmark (all pairs; and the less contaminated keepB pairs as a check)."""
import sys, pickle, json, numpy as np
sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws/agentP3')
import p3lib as P3
L = P3.L
G2 = np.round(np.arange(0, 1.0001, .02), 2)


def agg_over_flags(sg, f, off, how, tau=None):
    out = np.full(len(off) - 1, -np.inf)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        v = np.sort(sg[a:b][f[a:b]])[::-1]
        if not len(v): continue
        if how == 'max': out[j] = v[0]
        elif how == 'top2': out[j] = v[:2].mean()
        elif how == 'second': out[j] = v[1] if len(v) > 1 else v[0] - 10.
        elif how == 'mean': out[j] = v.mean()
        elif how == 'count': out[j] = float((v > tau).sum()) + 1e-3 * v[0]
    return out


R = {}
for bench in ('processbench', 'prmbench'):
    Z = pickle.load(open(f'{P3.OUT}/CACHE_{bench}.pkl', 'rb')); real, ps = Z['real'], Z['ps']
    npair = ps['npair']; offp = ps['off']; f = ps['f']; sg = ps['sg']; sA = ps['sA']
    cl_row = np.arange(offp[-1]) < offp[npair]; isw = ps['kerr'] >= 0
    tauC = P3.qtau(sg[cl_row & f], .51 if bench == 'processbench' else .46)
    out = {}
    # ---- (b) pure answer gates on aggregator over GAP flags, flags = all GAP flags of open answers
    for how in ('max', 'top2', 'second', 'mean', 'count'):
        A = agg_over_flags(sg, f, offp, how, tauC); Ar = agg_over_flags(real['sg'], real['f0'], real['off'], how, tauC)
        cv = []
        for b in P3.GRID:
            t = P3.qtau(A[~isw], b); cv.append(P3.pmetric(bench, f & L.expand(A > t, offp), ps))
        b, m = P3.pick(cv); t = P3.qtau(A[~isw], b); op = Ar > t
        out[f'b_gate_{how}'] = dict(beta=b, pmax=round(m, 3), real_open=round(float(op.mean()), 4))
    # ---- (b2) Rule C step filter AND answer-level aggregator gate (2D)
    for how in ('top2', 'second', 'count'):
        best = (-1, None)
        for bt in G2:
            tau = P3.qtau(sg[cl_row & f], bt); keep = f & (sg > tau)
            A = agg_over_flags(sg, f, offp, how, tau)
            for ba in G2:
                t = P3.qtau(A[~isw], ba); v = P3.pmetric(bench, keep & L.expand(A > t, offp), ps)
                if v > best[0] + 1e-12 or (abs(v - best[0]) <= 1e-12): best = (v, (bt, ba)) if v > best[0] + 1e-12 or best[1] is None or (bt, ba) > best[1] else best
        out[f'b2_C_and_{how}'] = dict(beta_ba=best[1], pmax=round(best[0], 3))
    # ---- (c) AND / OR with sA (answer score), 2D grids
    for mode in ('AND', 'OR', 'RESCUE'):
        for nm, idx in (('all', None), ('keepB', np.flatnonzero(ps['keepB']))):
            best = (-1, None)
            for bt in G2:
                tau = P3.qtau(sg[cl_row & f], bt); keep = f & (sg > tau)
                has = np.add.reduceat(keep.astype(int), offp[:-1]) > 0
                for ba in G2:
                    tA = P3.qtau(sA[~isw], ba); oA = sA > tA
                    if mode == 'AND': fl = keep & L.expand(oA, offp)
                    elif mode == 'OR': fl = f & ((sg > tau) | L.expand(oA, offp))
                    else: fl = keep | (f & L.expand(oA & ~has, offp))
                    v = P3.pmetric(bench, fl, ps, idx)
                    if v > best[0] + 1e-12: best = (v, (bt, ba))
            out[f'c_{mode}_{nm}'] = dict(beta_alpha=best[1], pmax=round(best[0], 3))
        print(bench, mode, out[f'c_{mode}_all'], out[f'c_{mode}_keepB'], flush=True)
    # Rule C on keepB pairs for reference
    idx = np.flatnonzero(ps['keepB']); cv = [P3.pmetric(bench, f & (sg > P3.qtau(sg[cl_row & f], b)), ps, idx) for b in G2]
    out['ruleC_family_keepB'] = dict(beta=float(G2[int(np.argmax(cv))]), pmax=round(max(cv), 3))
    R[bench] = out
    print(bench, json.dumps(out, default=str))
json.dump(R, open(f'{P3.OUT}/E3_EXPLORE.json', 'w'), indent=1, default=str)

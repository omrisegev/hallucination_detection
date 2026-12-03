"""agentP3 shared code (LABEL-FREE). Builds the real dev arrays and the matched-prefix pseudo-benchmark of Rule C by
calling agentS2/pseudo.py (prefix_pool, pipeline, pseudo_metric, subset_of) exactly as its main() does; nothing of the
frozen pipeline is reimplemented. No gold label (Cd.lab, Cd.err, Cd.y_ans, wrong_step, clean_step, keep, cls) is read.
Metadata used: Cd.sub / uid prefix (PB subset, for the PB-style average) and answer length n."""
import sys, json, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2')
from common import load_dev, RA, L, S, D, WDIR   # noqa: E402
import pseudo as PS                              # noqa: E402
OUT = f'{WS}/agentP3/out'
GRID = np.round(np.arange(0, 1.0001, .01), 2)


def build(bench, draws=10):
    """Real dev arrays + pseudo pairs (clean prefixes first, then wrong prefixes; same order as agentS2 main())."""
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    B = load_dev(bench, draws=draws)
    Cd, s0, f0, sC, sgC = B['Cd'], B['s0'], B['f0'], B['sC'], B['sgC']
    rho_sg = float(np.corrcoef(sgC, s0)[0, 1]); sg_sign = 1. if rho_sg >= 0 else -1.
    first_flag = L.pb_predict(f0, Cd.off)
    items_c, items_w, kk, fam, keepB = [], [], [], [], []
    for V in ('V3', 'V4'):
        P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
        assert drop == 0
        pj = RA.parent_index(P, Cd)
        for j in range(P.n):
            k = int(P.k[j])
            if k < 1: continue
            items_c.append((Cd, pj[j], k)); items_w.append((P, j, k)); kk.append(k); fam.append(V)
            keepB.append(first_flag[pj[j]] > k)
    kk = np.array(kk); fam = np.array(fam); keepB = np.array(keepB)
    Pc = PS.prefix_pool(items_c, bench); Pw = PS.prefix_pool(items_w, bench)
    rc, rw = PS.pipeline(Pc, B), PS.pipeline(Pw, B)
    npair = len(kk)
    off = np.r_[0, np.cumsum(np.r_[kk + 1, kk + 1])].astype(np.int64)
    ps = dict(s=np.r_[rc['s'], rw['s']], f=np.r_[rc['f'], rw['f']], sA=np.r_[rc['sA'], rw['sA']],
              sg=sg_sign * np.r_[rc['sg'], rw['sg']], kerr=np.r_[np.full(npair, -1), kk], off=off,
              sub=PS.subset_of(np.r_[Pc.uids, Pw.uids]), len=np.r_[kk + 1, kk + 1], fam=np.r_[fam, fam],
              keepB=np.r_[keepB, keepB], npair=npair,
              parent=np.r_[RA.parent_index(Pc, Cd) if False else np.array([it[1] for it in items_c]),
                           np.array([it[1] for it in items_c])],
              pos=np.r_[Pc.pos, Pw.pos])
    # parity with agentS2's stored pseudo arrays
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz')
    assert np.array_equal(Z['pseudo_kerr'], ps['kerr']) and np.array_equal(Z['pseudo_len'], ps['len'])
    assert np.array_equal(Z['pseudo_flags'], ps['f']) and np.allclose(Z['pseudo_sg'], ps['sg'], atol=0, rtol=0)
    assert np.allclose(Z['pseudo_sA'], ps['sA'], atol=0, rtol=0)
    real = dict(s0=s0, f0=f0, sC=sC, sg=sg_sign * sgC, off=Cd.off, n=np.diff(Cd.off), uids=Cd.uids,
                sub=(Cd.sub if bench == 'processbench' else np.full(Cd.n, 'prmbench')), pos=Cd.pos,
                flagsC=Z['flagsC'], FC=B['FC'])
    return B, real, ps


def pmetric(bench, flags, ps, idx=None):
    """PB-style or PRMScore-style pseudo-metric (agentS2 PS.pseudo_metric) on all pairs or on answer subset idx."""
    if idx is None:
        return PS.pseudo_metric(bench, flags, ps['off'], ps['kerr'], ps['sub'])
    off = ps['off']; offm = np.r_[0, np.cumsum(ps['len'][idx])].astype(np.int64)
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
    return PS.pseudo_metric(bench, flags[rows], offm, ps['kerr'][idx], ps['sub'][idx])


def qtau(ref, b):
    """agentS2 rule: tau = (1 - b) quantile of the reference values; b = 1 -> -inf, b = 0 -> max."""
    return -np.inf if b >= 1 else (np.max(ref) if b <= 0 else np.quantile(ref, 1 - b))


def pick(curve, grid=GRID):
    """agentS2 tie rule: argmax of the curve, ties -> the LARGEST grid value (more open)."""
    curve = np.asarray(curve)
    return float(grid[np.flatnonzero(curve >= curve.max() - 1e-12)].max()), float(curve.max())


def zero_share(fl, off):
    return float(np.mean(np.add.reduceat(fl.astype(int), off[:-1]) == 0))


def per_answer(x, off, fn):
    return np.array([fn(x[a:b]) for a, b in zip(off[:-1], off[1:])])

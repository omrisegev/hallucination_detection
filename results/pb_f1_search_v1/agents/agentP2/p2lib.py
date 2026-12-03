"""agentP2 shared LABEL-FREE library: dev pool without labels, the frozen matched-prefix pseudo-benchmark of agentS2
(rebuilt with agentS2/pseudo.py functions and checked against agentS2/out/RULES_<bench>.npz), and the threshold-family
rules. No gold label is read here: the label attributes of the dev pool are deleted right after load_dev, so any access
raises AttributeError.
"""
import sys, json, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1'); sys.path.insert(0, f'{WS}/agentS2')
from common import load_dev, RA, L, S, D, WDIR  # noqa: E402
import pseudo as PS  # noqa: E402

OUT = f'{WS}/agentP2/out'
LABEL_ATTRS = ('lab', 'err', 'y_ans', 'wrong_step', 'clean_step', 'keep', 'cls')
GRID = np.round(np.arange(0, 1.0001, .01), 2)          # the agentS2 beta grid


def strip_labels(Cd):
    for k in LABEL_ATTRS:
        if hasattr(Cd, k): delattr(Cd, k)


def gap_count(f, off):
    return np.add.reduceat(f.astype(int), off[:-1])


def local_pos(off):
    return np.concatenate([np.arange(b - a) for a, b in zip(off[:-1], off[1:])])


def build(bench, check=True):
    """Label-free: real dev pool + the agentS2 matched-prefix pseudo-benchmark (exactly as pseudo.py main())."""
    B = load_dev(bench, draws=10)
    Cd = B['Cd']; strip_labels(Cd); B['ev0'] = {'W': B['ev0']['W']}
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    s0, f0, sgC = B['s0'], B['f0'], B['sgC']
    sg_sign = 1. if np.corrcoef(sgC, s0)[0, 1] >= 0 else -1.
    items_c, items_w, kk, fam, pjs = [], [], [], [], []
    for V in ('V3', 'V4'):
        P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
        assert drop == 0
        pj = RA.parent_index(P, Cd)
        for j in range(P.n):
            k = int(P.k[j])
            if k < 1: continue
            items_c.append((Cd, pj[j], k)); items_w.append((P, j, k)); kk.append(k); fam.append(V); pjs.append(pj[j])
    kk = np.array(kk); fam = np.array(fam); pjs = np.array(pjs)
    Pc = PS.prefix_pool(items_c, bench); Pw = PS.prefix_pool(items_w, bench)
    rc, rw = PS.pipeline(Pc, B), PS.pipeline(Pw, B)
    npair = len(kk)
    off = np.r_[0, np.cumsum(np.r_[kk + 1, kk + 1])].astype(np.int64)
    nC = np.diff(Cd.off)
    Q = dict(npair=npair, off=off, f=np.r_[rc['f'], rw['f']], s=np.r_[rc['s'], rw['s']],
             sg=sg_sign * np.r_[rc['sg'], rw['sg']], sA=np.r_[rc['sA'], rw['sA']],
             kerr=np.r_[np.full(npair, -1), kk], sub=PS.subset_of(np.r_[Pc.uids, Pw.uids]),
             plen=np.r_[kk + 1, kk + 1], fam=np.r_[fam, fam], pj=np.r_[pjs, pjs], parent=np.r_[Pc.parent, Pw.parent])
    Q['npar'] = nC[Q['pj']]                                   # full length of the parent answer
    Q['pos'] = local_pos(off)
    Q['m'] = gap_count(Q['f'], off)                          # number of GAP candidates of each pseudo answer
    Q['rel_full'] = Q['pos'] / np.maximum(np.repeat(Q['npar'], np.diff(off)) - 1, 1)   # position relative to the FULL parent
    Q['rel_own'] = Q['pos'] / np.maximum(np.repeat(Q['plen'], np.diff(off)) - 1, 1)
    if check:
        Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz')
        assert np.array_equal(Z['pseudo_flags'], Q['f']) and np.allclose(Z['pseudo_sg'], Q['sg'], atol=0, rtol=0)
        assert np.array_equal(Z['pseudo_kerr'], Q['kerr']) and np.array_equal(Z['pseudo_len'], Q['plen'])
        assert np.array_equal(Z['pseudo_family'], Q['fam']) and np.array_equal(Z['pseudo_parent'], Q['parent'])
    R = dict(off=Cd.off, n=nC, f=f0, s=s0, sg=sg_sign * sgC, sC=B['sC'], pos=local_pos(Cd.off), m=gap_count(f0, Cd.off),
             sub=(Cd.sub if bench == 'processbench' else np.array(['all'] * Cd.n)), uids=Cd.uids, group=Cd.group)
    R['rel'] = R['pos'] / np.maximum(np.repeat(nC, nC) - 1, 1)
    return dict(bench=bench, B=B, Cd=Cd, Q=Q, R=R, sg_sign=sg_sign)


def pmetric(bench, flags, Q, idx=None):
    """agentS2 pseudo-metric on all pseudo answers or on the answer subset idx (pairs keep their clean+wrong halves)."""
    if idx is None:
        return PS.pseudo_metric(bench, flags, Q['off'], Q['kerr'], Q['sub'])
    off = Q['off']; rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
    offm = np.r_[0, np.cumsum(np.diff(off)[idx])].astype(np.int64)
    return PS.pseudo_metric(bench, flags[rows], offm, Q['kerr'][idx], Q['sub'][idx])


def qtau(ref, beta):
    """agentS2 convention: tau = (1 - beta) quantile of ref; beta >= 1 -> -inf; beta <= 0 -> max(ref)."""
    if beta >= 1: return -np.inf
    if beta <= 0: return float(np.max(ref))
    return float(np.quantile(ref, 1 - beta))


def ref_clean_flagged(Q):
    """Rule C reference: sg at GAP-flagged pseudo-clean steps."""
    e = Q['off'][Q['npair']]
    return Q['sg'][:e][Q['f'][:e]]


def argmax_largest(curve, grid=GRID):
    """agentS2 tie rule: the LARGEST grid value among maxima."""
    curve = np.asarray(curve, float)
    return float(grid[np.flatnonzero(curve >= curve.max() - 1e-12)].max())


def zero_share(fl, off):
    return float(np.mean(gap_count(fl, off) == 0))

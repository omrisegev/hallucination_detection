"""agentP1 shared code (LABEL-FREE). Location readouts for Rule C's opened answers + the synthetic location benchmark.

Nothing in this file reads a gold label (Cd.lab, Cd.err, Cd.y_ans, wrong_step, clean_step, keep, cls) or the label-based
entries of load_dev's ev0 (only ev0['W'], the L-SML linear map, is used). Cd.sub (PB subset name) is not used here.

Rule C (agentS2, frozen): flags K = GAP(s0) & (sg > tau); open iff K non-empty; report = min K.
A location readout keeps the open set of Rule C EXACTLY and only changes the reported step r of an opened answer.
Flag set of a readout (used for PRMBench and for the PB prediction = earliest flag): K restricted to steps >= r, plus r.

Synthetic location benchmark: every dev V3 / V4 child (FULL answer, step k corrupted, k >= 1), scored by the real-answer
pipeline of load_dev (R0 -> s = X @ W -> GAP; sg = RankGauss(dev pool) @ Wg), Rule C's gate with the frozen tau.
Target = exact hit of k among opened children, with parent filters against the parent's own earlier real errors.
"""
import sys, json, numpy as np

WS = '/private/tmp/claude-501/-Users-osegev--claude-spares-spare-JTgKY9/31a11951-805c-4d07-939e-71b3e40b6a69/scratchpad/pbf1_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L, S, D, WDIR  # noqa: E402

BETA_C = {'processbench': .51, 'prmbench': .46}      # Rule C's frozen beta (agentS2/FROZEN.md)


def rule_c_tau(bench):
    """Exact tau of Rule C from agentS2's stored pseudo-benchmark arrays (no label involved)."""
    Z = np.load(f'{WS}/agentS2/out/RULES_{bench}.npz')
    kerr, plen, psg, pfl = Z['pseudo_kerr'], Z['pseudo_len'], Z['pseudo_sg'], Z['pseudo_flags']
    npair = int((kerr < 0).sum()); off = np.r_[0, np.cumsum(plen)].astype(np.int64)
    refv = np.sort(psg[:off[npair]][pfl[:off[npair]]])
    return float(np.quantile(refv, 1 - BETA_C[bench])), refv, Z


def full_pipeline(P, B):
    """Real-answer pipeline of load_dev applied to another pool (full answers): R0 -> s = X @ W -> GAP; sg."""
    raw = D.readout(P)
    X = L.r0_cols(raw, P.act, P.off); W = np.asarray(B['ev0']['W'], float)
    s = X @ W; f = L.gap_flags(s, P.off)
    g = B['AM'].rg(raw, P.act) @ B['AM'].Wg
    return s, f, g


def setup(bench, draws=10):
    B = load_dev(bench, draws=draws)
    Cd = B['Cd']
    tau, refv, Z = rule_c_tau(bench)
    assert (Z['uids'] == Cd.uids).all()
    assert np.corrcoef(B['sgC'], B['s0'])[0, 1] > 0          # Rule C orientation (+1 on both benchmarks)
    flagsC = B['f0'] & (B['sgC'] > tau)
    assert np.array_equal(flagsC, Z['flagsC'])
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    ch = {}
    for V in ('V3', 'V4'):
        P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
        assert drop == 0 and (P.k >= 1).all()
        s, f, g = full_pipeline(P, B)
        ch[V] = dict(P=P, pj=RA.parent_index(P, Cd), k=P.k.astype(int), s=s, f=f, g=g, off=P.off)
    return dict(bench=bench, B=B, Cd=Cd, tau=tau, refv=refv, flagsC=flagsC, ch=ch)


def thr_of(refv, b):
    """Threshold family on Rule C's own reference (pseudo-clean GAP-flagged sg): (1 - b) quantile; b = beta -> tau."""
    if b >= 1: return -np.inf
    if b <= 0: return float(refv.max())
    return float(np.quantile(refv, 1 - b))


# ------------------------------------------------------------------ readouts (one answer at a time)
def _runs_start(above, m):
    """Start of the contiguous True run of `above` that contains index m (m itself assumed True or used as anchor)."""
    t = m
    while t > 0 and above[t - 1]: t -= 1
    return t


def cp_split(x):
    """Single mean-shift change point: argmax_{1 <= t <= n-1} sqrt(t (n - t) / n) (mean x[t:] - mean x[:t]).
    Returns (t*, statistic); n == 1 -> (0, 0)."""
    n = len(x)
    if n < 2: return 0, 0.
    c = np.cumsum(x); tot = c[-1]; t = np.arange(1, n)
    left = c[:-1] / t; right = (tot - c[:-1]) / (n - t)
    w = np.sqrt(t * (n - t) / n) * (right - left)
    i = int(np.argmax(w)); return i + 1, float(w[i])


def report_one(name, s, f, g, tau, P):
    """Reported step of ONE opened answer under readout `name` (P: dict of parameters / thresholds).
    s: head-1 score, f: GAP flags, g: head-2 score (numpy arrays of the answer). Caller guarantees K non-empty."""
    K = np.flatnonzero(f & (g > tau)); c0 = int(K[0])
    if name == 'C0': return c0
    if name == 'F0': return int(np.flatnonzero(f)[0])
    if name == 'FG':                    # earliest GAP flag with g > thr (thr <= tau)
        return int(np.flatnonzero(f & (g > P['thr']))[0])
    if name == 'XG':                    # earliest step with g > thr (first crossing of head 2)
        return int(np.flatnonzero(g > P['thr'])[0])
    if name == 'MK': return int(K[np.argmax(g[K])])
    if name == 'MA': return int(np.argmax(g))
    if name == 'MS': return int(K[np.argmax(s[K])])
    if name == 'RO':                    # onset of the run (g > thr) that leads to the max-g surviving flag
        m = int(K[np.argmax(g[K])]); return _runs_start(g > P['thr'], m)
    if name == 'BO':                    # back off from C0 while the previous step has g > thr
        return _runs_start(g > P['thr'], c0)
    if name == 'BOS':                   # back off from C0 while the previous step has answer-z(s) > c
        z = (s - s.mean()) / max(s.std(), 1e-8); return _runs_start(z > P['c'], c0)
    if name in ('JK', 'JKs'):           # surviving flag with the largest jump over the mean of its earlier steps
        x = g if name == 'JK' else s; base0 = P['g0'] if name == 'JK' else 0.
        cm = np.cumsum(x); prev = np.r_[base0, cm[:-1] / np.arange(1, len(x))]
        j = x - prev; return int(K[np.argmax(j[K])])
    if name in ('JE', 'JEs'):           # earliest surviving flag whose jump over the earlier mean exceeds c, else C0
        x = g if name == 'JE' else s; base0 = P['g0'] if name == 'JE' else 0.
        cm = np.cumsum(x); prev = np.r_[base0, cm[:-1] / np.arange(1, len(x))]
        ok = K[(x - prev)[K] > P['c']]; return int(ok[0]) if len(ok) else c0
    if name in ('RMK',):                # earliest surviving flag that is a strict running max of g
        rm = np.maximum.accumulate(np.r_[-np.inf, g[:-1]])
        ok = K[g[K] > rm[K]]; return int(ok[0]) if len(ok) else c0
    if name in ('CPg', 'CPs'):          # change point of g (or s); report it if it is <= C0 ... else C0
        x = g if name == 'CPg' else s; t, _ = cp_split(x)
        return t if t <= c0 else c0
    if name in ('CPgK', 'CPsK'):        # first surviving flag at or after the change point (else C0)
        x = g if name == 'CPgK' else s; t, _ = cp_split(x)
        ok = K[K >= t]; return int(ok[0]) if len(ok) else c0
    if name in ('CPgX',):               # change point of g, unconditionally
        t, _ = cp_split(g); return t
    raise KeyError(name)


def reports(name, s, f, g, off, tau, P=None, open_=None):
    """Reported step per answer (-1 where Rule C is closed)."""
    P = P or {}
    out = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if open_ is not None and not open_[j]: continue
        ff, gg = f[a:b], g[a:b]
        if not (ff & (gg > tau)).any(): continue
        out[j] = report_one(name, s[a:b], ff, gg, tau, P)
    return out


def flags_from_report(fK, off, r):
    """Flag set of a readout: Rule C's flags at steps >= r, plus r (r = -1 -> no flags). PB prediction = r."""
    fl = np.zeros(off[-1], bool)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if r[j] < 0: continue
        seg = fK[a:b].copy(); seg[:r[j]] = False; seg[r[j]] = True; fl[a:b] = seg
    return fl


def open_mask(f, g, off, tau):
    return np.add.reduceat((f & (g > tau)).astype(int), off[:-1]) > 0


# ------------------------------------------------------------------ additional readouts (exploration round 2)
def epi_split(x):
    """Epidemic (two change points) segment: argmax over 0 <= a < b <= n, (a, b) != (0, n), of
    sqrt(L (n - L) / n) (mean x[a:b] - mean of the rest), L = b - a. Returns (a, b, statistic); n == 1 -> (0, 1, 0)."""
    n = len(x)
    if n < 2: return 0, 1, 0.
    c = np.r_[0., np.cumsum(x)]; tot = c[-1]; best = (-np.inf, 0, n)
    for a in range(n):
        b = np.arange(a + 1, n + 1); Lb = b - a
        ok = Lb < n
        if not ok.any(): continue
        b, Lb = b[ok], Lb[ok]
        ins = (c[b] - c[a]) / Lb; out = (tot - (c[b] - c[a])) / (n - Lb)
        w = np.sqrt(Lb * (n - Lb) / n) * (ins - out); i = int(np.argmax(w))
        if w[i] > best[0]: best = (float(w[i]), a, int(b[i]))
    return best[1], best[2], best[0]


def report_two(name, s, f, g, tau, P):
    """Round-2 readouts (same contract as report_one)."""
    K = np.flatnonzero(f & (g > tau)); c0 = int(K[0])
    z = (s - s.mean()) / max(s.std(), 1e-8)
    if name in ('CPsG', 'CPgG'):        # change point (if < C0) only when the CP step itself has g > thr, else C0
        t, _ = cp_split(s if name == 'CPsG' else g)
        return t if (t < c0 and g[t] > P['thr']) else c0
    if name in ('CPsZ', 'CPgZ'):        # change point (if < C0) only when the CP step has answer-z(s) > c, else C0
        t, _ = cp_split(s if name == 'CPsZ' else g)
        return t if (t < c0 and z[t] > P['c']) else c0
    if name in ('CPsW', 'CPgW'):        # change point (if < C0) only when the CP statistic exceeds c (in sd units of x)
        x = s if name == 'CPsW' else g; t, w = cp_split(x)
        return t if (t < c0 and w / max(x.std(), 1e-8) > P['c']) else c0
    if name in ('CPsP', 'CPgP'):        # change point searched inside 1..C0 only (onset of the rise that reaches C0)
        x = (s if name == 'CPsP' else g)[:c0 + 1]
        if c0 == 0: return 0
        t, _ = cp_split(x); return t
    if name in ('EPs', 'EPg'):          # epidemic segment onset (if <= C0, else C0)
        a, _, _ = epi_split(s if name == 'EPs' else g); return a if a <= c0 else c0
    if name in ('EPsX', 'EPgX'):        # epidemic onset unconditionally
        a, _, _ = epi_split(s if name == 'EPsX' else g); return a
    if name == 'BOS1':                  # back off at most ONE step from C0 if answer-z(s) of the previous step > c
        return c0 - 1 if (c0 > 0 and z[c0 - 1] > P['c']) else c0
    if name == 'BOSF':                  # back off from C0 over GAP-flagged previous steps only (contiguous flags)
        return _runs_start(f, c0)
    if name == 'BOSG':                  # back off while previous step has z(s) > c AND g > thr
        return _runs_start((z > P['c']) & (g > P['thr']), c0)
    if name == 'BOR':                   # back off while previous step's s is within delta (answer-z units) of C0's s
        return _runs_start(z > z[c0] - P['d'], c0)
    raise KeyError(name)


def reports2(name, s, f, g, off, tau, P=None):
    P = P or {}
    out = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        ff, gg = f[a:b], g[a:b]
        if not (ff & (gg > tau)).any(): continue
        out[j] = report_two(name, s[a:b], ff, gg, tau, P)
    return out


# ------------------------------------------------------------------ round-3 readouts
def report_three(name, s, f, g, tau, P):
    K = np.flatnonzero(f & (g > tau)); c0 = int(K[0])
    if name in ('CPsPG', 'CPgPG'):      # change point inside 0..C0 (onset of the rise reaching C0), kept only if g > thr
        if c0 == 0: return 0
        t, _ = cp_split((s if name == 'CPsPG' else g)[:c0 + 1])
        return t if g[t] > P['thr'] else c0
    if name in ('CPgGF', 'CPsGF'):      # CP (if < C0) when the CP step has g > thr or is a GAP flag
        t, _ = cp_split(g if name == 'CPgGF' else s)
        return t if (t < c0 and (g[t] > P['thr'] or f[t])) else c0
    if name == 'CPmG':                  # CP of the answer-standardised mean of s and g, guarded by g > thr
        zs = (s - s.mean()) / max(s.std(), 1e-8); zg = (g - g.mean()) / max(g.std(), 1e-8)
        t, _ = cp_split((zs + zg) / 2); return t if (t < c0 and g[t] > P['thr']) else c0
    if name == 'CPgGR':                 # CP of g (if < C0), guarded: every step t*..C0 has g > thr
        t, _ = cp_split(g); return t if (t < c0 and (g[t:c0 + 1] > P['thr']).all()) else c0
    if name == 'CPgGJ':                 # CP of g (if < C0), guarded: g[t*] > thr and g[t*] > g[t*-1] (a jump)
        t, _ = cp_split(g); return t if (t < c0 and g[t] > P['thr'] and (t == 0 or g[t] > g[t - 1])) else c0
    raise KeyError(name)


def reports3(name, s, f, g, off, tau, P=None):
    P = P or {}
    out = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        ff, gg = f[a:b], g[a:b]
        if not (ff & (gg > tau)).any(): continue
        out[j] = report_three(name, s[a:b], ff, gg, tau, P)
    return out

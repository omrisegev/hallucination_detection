"""SynCal-step0-stable-v1: shared code. DEV SIDE ONLY. Run every script with  .venv/bin/python -B .

Label boundary:
- `features()` returns feature-only arrays: Phase.features (FEATURE_KEYS, no lab / err / keep) and the
  label-free FROZEN SynCal / Step 534 dev arrays.
- `labels()` is the only function here that reads a correctness field. Each call is recorded in LABELS_READ, so a
  fitting script can assert that it never read one.
- Every fitting function takes feature arrays only.

Reused code, imported read-only and never edited:
- partition_stability/ps_common.py (Step 535): head2_fit, canon, part_to_c and the group bootstrap;
- redteam_C/rt_common.py, through it: G = the Step 534 run.py, with transfer, syncal_count and TAU;
- the snapshot ssl_lib (L) and run_analysis (RA);
- the rule-C calibration module A.
"""
import hashlib
import json
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PS_DIR = ROOT / 'results' / 'ssl_placebo_mechanism_v1_2026-12-02' / 'partition_stability'
sys.path.insert(0, str(PS_DIR))
import ps_common as P  # noqa: E402  (imports rt_common -> Step 534 run.py; reads no data at import)

C, G, Pos, L, R, FU = P.C, P.G, P.Pos, P.L, P.R, P.FU
Phase, A, RA = R.Phase, R.A, G.RA
BENCHES = ('processbench', 'prmbench')
M = 16
TRIO = (2, 11, 12)                      # chosen_surprisal, realized_z, realized_drv
TAU = dict(G.TAU)                       # SynCal's frozen rule-C thresholds
K_SYNCAL = {'processbench': 1143, 'prmbench': 5444}

# Constants fixed by PROTOCOL.md.
B_CONSENSUS = 200
SEED_CONSENSUS = {'processbench': 20261204, 'prmbench': 20261205}
THRESHOLD = 0.5                          # co-assignment edge: A_ij > 0.5
SEED_P2, N_P2 = 20261206, 20
P3_SEEDS = tuple(range(5))               # default_rng(3000 + s)
SEED_STABILITY, N_OUTER, N_INNER = 20261207, 200, 50
SEED_CROSS = 20261208
DRAWS, SEED_BOOT, MARGIN_PRMB = G.DRAWS, G.SEED, -0.50
assert (DRAWS, SEED_BOOT) == (2000, 20261118)

LABELS_READ = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positions(off):
    return np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))


# ----------------------------------------------------------------------------------------------- loaders
def features(bench):
    """Feature-only dev arrays. No correctness field is read."""
    z = Phase.features(bench)
    assert not {'lab', 'err', 'keep'} & set(z), 'feature loader returned a label key'
    fz = C.frozen(bench, 'dev')
    assert not {'lab', 'err', 'keep'} & set(fz)
    uids, off = z['uids'].astype(str), z['off']
    assert np.array_equal(fz['uids'].astype(str), uids) and np.array_equal(fz['off'], off)
    gap, syn = fz['gap'].astype(bool), fz['syncal_frozen'].astype(bool)
    assert np.array_equal(gap, z['flags_gap'].astype(bool)) and np.array_equal(syn, z['flags_final'].astype(bool))
    k = G.syncal_count(bench, syn, off)
    assert k == K_SYNCAL[bench], k
    return SimpleNamespace(bench=bench, z=z, fz=fz, uids=uids, off=off, raw=z['raw'], act=z['act'].astype(bool),
                           group=z['group'].astype(str), sub=z['sub'], pos=positions(off), last=off[1:] - 1,
                           gap=gap, syn=syn, s1=z['score1'], k=k)


def labels(bench):
    """Dev labels from the dev replay npz (never rt_common.labels, which reads every answer's gold label)."""
    LABELS_READ.append(bench)
    with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in ('uids', 'off', 'lab', 'sub', 'err', 'keep', 'group')}
    return SimpleNamespace(bench=bench, uids=d['uids'].astype(str), off=d['off'], lab=d['lab'], sub=d['sub'],
                           err=d['err'].astype(bool), keep=d['keep'].astype(bool), group=d['group'])


def pseudo(bench):
    """The archived prefix pseudo-benchmark that produced rule C's tau (DEC1 history_parity), feature-only."""
    known = A.load_npz(A.HERE / f'{bench}_SYNTHETIC.npz')
    archive = A.load_npz(A.REF / f'RULES_{bench}.npz')
    assert np.array_equal(known['parent'], archive['pseudo_parent']) and np.array_equal(known['kerr'], archive['pseudo_kerr'])
    assert np.array_equal(np.diff(known['off']), archive['pseudo_len'])
    known['n_pairs'] = (known['off'].size - 1) // 2
    assert known['off'].size == 2 * known['n_pairs'] + 1
    return SimpleNamespace(known=known, archive=archive, gap=archive['pseudo_flags'].astype(bool),
                           pos=positions(known['off']))


# ----------------------------------------------------------------------------------------------- head 2
def rankgauss(raw, act):
    rg = L.RankGauss(raw, act)
    return rg, rg(raw, act)


def free_partition(x2):
    """The frozen free L-SML group rule (lowest Eq.14 residual over spectral proposals, K = 2..8)."""
    _, d = L.lsml(x2)
    return P.canon_from_c(d['c']), float(d['residual']), d['grouping_diag']


def fit_free(x2, s1):
    return P.head2_fit(x2, s1)


def fit_partition(x2, s1, part):
    return P.head2_fit(x2, s1, groups=P.part_to_c(part, M))


def fit_mean(x2, s1):
    """Equal-weight mean of the 16 channels with Phase.fit_maps' sign rule."""
    s = x2.mean(1)
    sign = 1. if np.corrcoef(s1, s)[0, 1] >= 0 else -1.
    return SimpleNamespace(w2=np.full(M, sign / M), s2=sign * s)


def step0_delta(s, pos):
    """Retired in Stage B1 (score-level rule, kept for the Stage A record): median score at position 0 minus median
    score at positions >= 1."""
    return float(np.median(s[pos == 0]) - np.median(s[pos >= 1]))


def trio_deltas(x2, pos):
    """PROTOCOL.md section 2: for c in (2, 11, 12), median(x2 at position 0) - median(x2 at positions >= 1), over all
    the given steps, with no labels."""
    return np.array([np.median(x2[pos == 0, c]) - np.median(x2[pos >= 1, c]) for c in TRIO])


def center_trio(x2, where, deltas):
    """Subtract each trio delta from its channel at the rows `where` (a boolean mask or row indices) only."""
    out = np.array(x2, float, copy=True)
    for c, d in zip(TRIO, deltas):
        out[where, c] -= d
    return out


def shift(s, where, delta):
    out = np.asarray(s, float).copy()
    out[where] -= delta
    return out


# ----------------------------------------------------------------------------------------------- consensus partition
def group_bootstrap(units, off, rng):
    """P.group_bootstrap_rows (same RNG use and output), plus the drawn-unit instance of every resampled answer.
    Instances, not original group ids, are the units of an inner bootstrap (a group drawn twice is two units)."""
    u, inv = np.unique(units, return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(u))]
    draw = rng.integers(0, len(u), len(u))
    answers = np.concatenate([members[j] for j in draw])
    instance = np.concatenate([np.full(len(members[j]), i) for i, j in enumerate(draw)])
    rows = np.concatenate([np.arange(off[a], off[a + 1]) for a in answers])
    new_off = np.r_[0, np.cumsum(np.diff(off)[answers])].astype(int)
    return answers, instance, rows, new_off


def bootstrap_partitions(raw, act, off, units, draws, seed):
    """Free-rule partitions of `draws` question-group bootstrap resamples; RankGauss refitted on each resample."""
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(draws):
        _, _, rows, _ = group_bootstrap(units, off, rng)
        _, x2 = rankgauss(raw[rows], act[rows])
        parts.append(free_partition(x2)[0])
    return parts


def coassignment(parts):
    A_ = np.zeros((M, M))
    for p in parts:
        for g in p:
            idx = np.asarray(g, int)
            A_[np.ix_(idx, idx)] += 1
    return A_ / len(parts)


def components(adj):
    comp = np.full(len(adj), -1)
    k = 0
    for i in range(len(adj)):
        if comp[i] >= 0:
            continue
        comp[i], stack = k, [i]
        while stack:
            u = stack.pop()
            for v in np.flatnonzero(adj[u]):
                if comp[v] < 0:
                    comp[v] = k
                    stack.append(v)
        k += 1
    return comp


def consensus(parts):
    """Connected components of A_ij > 0.5; most frequent partition if that gives K < 2 or K > 8."""
    A_ = coassignment(parts)
    part, rule = P.canon_from_c(components(A_ > THRESHOLD)), 'components'
    count = Counter(parts)
    if not 2 <= len(part) <= 8:
        top = max(count.values())
        part, rule = sorted((p for p, n in count.items() if n == top), key=lambda p: (len(p), p))[0], 'modal'
    off_diag = A_[~np.eye(M, dtype=bool)]
    return SimpleNamespace(part=part, rule=rule, A=A_, margin=float(np.abs(off_diag - THRESHOLD).min()),
                           frequencies=[(P.pstr(p), n) for p, n in count.most_common()],
                           share=count[part] / len(parts))


# ----------------------------------------------------------------------------------------------- placebos
def random_partitions(part, n=N_P2, seed=SEED_P2):
    """n distinct random partitions with the consensus group sizes; the consensus and repeats are redrawn."""
    sizes = [len(g) for g in part]
    rng = np.random.default_rng(seed)
    seen, out = {tuple(part)}, []
    while len(out) < n:
        p = P.canon(np.split(rng.permutation(M), np.cumsum(sizes)[:-1]))
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def trio_noise(raw, s):
    rng = np.random.default_rng(3000 + s)
    out = raw.copy()
    for j in TRIO:
        out[:, j] = rng.standard_normal(len(raw))
    return out


# ----------------------------------------------------------------------------------------------- folds and agreement
def cross_folds(group):
    """Answer-level fold-A mask: permute the unique groups (seed 20261208); the first half is fold A."""
    u = np.unique(group)
    perm = np.random.default_rng(SEED_CROSS).permutation(len(u))
    a = set(u[perm[:len(u) // 2]].tolist())
    return np.array([g in a for g in group])


def subset_answers(off, mask):
    answers = np.flatnonzero(mask)
    rows = np.concatenate([np.arange(off[a], off[a + 1]) for a in answers])
    return answers, rows, np.r_[0, np.cumsum(np.diff(off)[answers])].astype(int)


def ari(p, q):
    """Adjusted Rand index of two partitions of the 16 channels; a channel missing from one is its own group."""
    def labels_of(part):
        c = np.full(M, -1)
        for g, idx in enumerate(part):
            c[list(idx)] = g
        missing = np.flatnonzero(c < 0)
        c[missing] = c.max() + 1 + np.arange(len(missing))
        return c
    a, b = labels_of(p), labels_of(q)
    table = np.zeros((a.max() + 1, b.max() + 1), int)
    np.add.at(table, (a, b), 1)
    index = sum(comb(int(x), 2) for x in table.ravel())
    sa = sum(comb(int(x), 2) for x in table.sum(1))
    sb = sum(comb(int(x), 2) for x in table.sum(0))
    expected = sa * sb / comb(M, 2)
    top = (sa + sb) / 2
    return 1.0 if top == expected else float((index - expected) / (top - expected))


# ----------------------------------------------------------------------------------------------- scoring (labels)
def boot(lab):
    return Pos.Boot(lab.group, draws=DRAWS, seed=SEED_BOOT)


def score(lab, flags, b):
    data = SimpleNamespace(bench=lab.bench, off=lab.off, lab=lab.lab, sub=lab.sub, err=lab.err, keep=lab.keep)
    pred = L.pb_predict(flags, lab.off)
    out = RA.score_flags(data, flags, b.W, b.gi, pred)
    indep = P.metric(lab.bench, flags, lab)
    key = 'F1' if lab.bench == 'processbench' else 'PRMScore'
    assert abs(indep - out[key]) < 1e-9, (indep, out[key])
    return out


def contrast(a, b, key, margin=0.0):
    d = a['_boot'][key] - b['_boot'][key]
    lo, hi = L.ci(d)
    return dict(delta=float(d[0]), ci=[lo, hi], share_le_margin=float(np.mean(d[1:] <= margin)), margin=margin)


def save(path, obj):
    P.save(path, obj)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 2)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float) + '\n')


def load_json(path):
    return json.loads(Path(path).read_text())

"""Independent ProcessBench F1 + group-cluster paired bootstrap (written from the paper's definition)."""
import json, numpy as np

def first_flag(mask, offsets):
    out = np.full(len(offsets) - 1, -1)
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        idx = np.flatnonzero(mask[a:b])
        if idx.size: out[i] = idx[0]
    return out

def pb_f1(pred, lab, sub, w=None):
    if w is None: w = np.ones(len(pred))
    f1s = []
    for s in np.unique(sub):
        m = sub == s
        e = m & (lab >= 0); c = m & (lab < 0)
        ae = (w[e] * (pred[e] == lab[e])).sum() / max(w[e].sum(), 1e-12)
        ac = (w[c] * (pred[c] < 0)).sum() / max(w[c].sum(), 1e-12)
        f1s.append(0 if ae + ac == 0 else 2 * ae * ac / (ae + ac))
    return 100 * np.mean(f1s)

def paired_boot(pa, pb, lab, sub, groups, draws=4000, seed=7):
    rng = np.random.default_rng(seed)
    ug, gi = np.unique(groups, return_inverse=True)
    base = pb_f1(pa, lab, sub) - pb_f1(pb, lab, sub)
    d = np.empty(draws)
    for k in range(draws):
        cnt = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        w = cnt[gi].astype(float)
        d[k] = pb_f1(pa, lab, sub, w) - pb_f1(pb, lab, sub, w)
    return base, np.percentile(d, [2.5, 97.5]), (d <= 0).mean()

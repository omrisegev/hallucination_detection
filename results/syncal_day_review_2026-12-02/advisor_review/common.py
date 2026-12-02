"""Independent label derivation, metrics and paired group bootstrap (advisor review, 2026-12-02).

Reads only raw repo inputs (SPLIT.json, PB gold, PRMBench labels, STEPS npz offsets/nonempty) and the frozen
prediction arrays. Imports nothing from the repo.
"""
import json
import numpy as np

ROOT = '/Users/osegev/Desktop/hallucination_detection'
META = ROOT + '/results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata'
SPLIT = META + '/SPLIT.json'
PRMB = META + '/prmbench_C_labels.json'
GOLD = ROOT + '/results/prm_boost_processbench_v1/local/processbench_gold.json'
STEPS = ROOT + '/results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_{}_C.npz'
FROZEN534 = ROOT + '/results/ssl_corrected_global_score_v1_2026-12-01/FROZEN_{}_{}.npz'
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
SEED, DRAWS = 20261118, 2000


def labels(bench, side):
    """Own derivation. PB: empty steps dropped (as the frozen step arrays do), gold index mapped to local index.
    PRMBench: all steps kept, 1-based error_steps, official mask = classification != 'correct'."""
    split = json.load(open(SPLIT))[bench]
    F = np.load(STEPS.format(bench), allow_pickle=False)
    uids, offsets, nonempty = F['uids'].astype(str), F['offsets'].astype(np.int64), F['nonempty'].astype(bool)
    keep_rows = nonempty if bench == 'processbench' else np.ones(len(nonempty), bool)
    sel = np.array([split[u][1] == side for u in uids])
    out_uids, off, group = [], [0], []
    lab, sub, err, keep, cls = [], [], [], [], []
    gold = {r['uid']: r for r in json.load(open(GOLD))} if bench == 'processbench' else None
    prm = {r['idx']: r for r in json.load(open(PRMB))} if bench == 'prmbench' else None
    n_bad_ann = 0
    for j, u in enumerate(uids):
        if not sel[j]:
            continue
        a, b = offsets[j], offsets[j + 1]
        kr = keep_rows[a:b]
        n_local = int(kr.sum())
        out_uids.append(u)
        off.append(off[-1] + n_local)
        group.append(split[u][0])
        if bench == 'processbench':
            g = gold[u]
            assert g['n_steps'] == b - a, (u, g['n_steps'], b - a)
            if g['label'] < 0:
                lab.append(-1)
            else:
                assert kr[g['label']], (u, 'gold on empty step')
                lab.append(int(kr[:g['label']].sum()))
            sub.append(g['subset'])
        else:
            r = prm[u]
            n = b - a
            assert r['n_steps'] == n, (u, r['n_steps'], n)
            e = np.isin(np.arange(1, n + 1), r['error_steps'])
            n_bad_ann += int(sum(1 for s in r['error_steps'] if s > n or s < 1))
            err.append(e)
            keep.append(np.full(n, r['classification'] != 'correct'))
            cls.append(r['classification'])
            lab.append(int(np.flatnonzero(e)[0]) if e.any() else -1)
    d = dict(bench=bench, side=side, uids=np.array(out_uids), off=np.array(off, np.int64),
             group=np.array(group), lab=np.array(lab, np.int64))
    if bench == 'processbench':
        d['sub'] = np.array(sub)
    else:
        d['err'] = np.concatenate(err)
        d['keep'] = np.concatenate(keep)
        d['cls'] = np.array(cls)
        d['n_out_of_range_annotations'] = n_bad_ann
    return d


def first_flag(flags, off):
    pred = np.full(len(off) - 1, -1, np.int64)
    for j in range(len(off) - 1):
        f = np.flatnonzero(flags[off[j]:off[j + 1]])
        if f.size:
            pred[j] = f[0]
    return pred


def boot_weights(group, draws=DRAWS, seed=SEED):
    """Row 0 = point estimate (all ones); rows 1..draws = group multiplicities over sorted unique groups."""
    u, gi = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(seed)
    G = len(u)
    W = np.ones((draws + 1, G))
    for d in range(draws):
        W[d + 1] = np.bincount(rng.integers(0, G, G), minlength=G)
    return W, gi, G


def _group_sum(values, gi, G):
    return np.bincount(gi, weights=values.astype(float), minlength=G)


def pb_f1_boot(pred, lab, sub, gi, W):
    """PB official F1 (mean over 4 subsets of harmonic mean of error-acc and clean-acc), for every weight row."""
    G = W.shape[1]
    f1s = []
    parts = {}
    for s in SUBSETS:
        e = (sub == s) & (lab >= 0)
        c = (sub == s) & (lab < 0)
        hit = e & (pred == lab)
        ok = c & (pred < 0)
        ea = (W @ _group_sum(hit, gi, G)) / (W @ _group_sum(e, gi, G))
        ca = (W @ _group_sum(ok, gi, G)) / (W @ _group_sum(c, gi, G))
        f1 = np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-300), 0.0) * 100
        parts[s] = (100 * ea, 100 * ca, f1)
        f1s.append(f1)
    return np.mean(f1s, axis=0), parts


def prmscore_boot(flags, err, keep, off, gi, W):
    """PRMScore = 50 * (F1 correct-positive + F1 error-positive), pooled over official-mask steps, every weight row."""
    G = W.shape[1]
    ans = np.repeat(np.arange(len(off) - 1), np.diff(off))
    sg = gi[ans]
    k = keep
    tp_c = _group_sum(~err & ~flags & k, sg, G)    # correct step, not flagged
    fn_c = _group_sum(~err & flags & k, sg, G)     # correct step, flagged
    fp_c = _group_sum(err & ~flags & k, sg, G)     # error step, not flagged
    tp_e = _group_sum(err & flags & k, sg, G)      # error step, flagged
    TPc, FNc, FPc, TPe = W @ tp_c, W @ fn_c, W @ fp_c, W @ tp_e
    f1c = 2 * TPc / (2 * TPc + FPc + FNc)
    f1e = 2 * TPe / (2 * TPe + FNc + FPc)
    return 50 * (f1c + f1e)


def summarize(delta_rows):
    point = float(delta_rows[0])
    draws = delta_rows[1:]
    return dict(delta=point, ci=[float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                share_le0=float(np.mean(draws <= 0)))

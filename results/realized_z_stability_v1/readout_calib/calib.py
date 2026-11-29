"""Readout calibration on the synthetic benchmark v2 (V6/V7/V8) with a position x length stratified AUC.

Selection uses ONLY synthetic dev answers (known planted step k). Real PB/PRMBench labels are used only to score the
frozen choice (dev and test sides reported separately). CPU.

Stratified AUC: positives = the (first) wrong step of each answer; negatives = steps strictly before it (clean answers:
all steps). The AUC is computed inside each stratum (step index j capped at 9) x (log ntok tercile of the benchmark),
then averaged with weights = number of positives. Position and step length cannot produce a stratified AUC != .5.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1'))
import ssl_data as SD  # noqa: E402

W = Path('/mnt/user-data/uploads/hd_collection_data/ssl_one_experiment_v1')
GOLD = ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json'
CANDS = ['top1', 'top2', 'top5', 'top10', 'top20', 'mean', 'median', 'p90']
SYN = ('V6', 'V7', 'V8')


def first_wrong(P):
    if P.V != 'C':
        return P.k.copy()
    if P.bench == 'processbench':
        return P.lab.copy()
    fw = np.full(P.n, -1)
    for j, (a, b) in enumerate(zip(P.off[:-1], P.off[1:])):
        e = P.err[a:b]
        if e.any(): fw[j] = int(np.argmax(e))
    return fw


def strata(P, fw, edges):
    ns = np.diff(P.off); ans = np.repeat(np.arange(P.n), ns); pos = P.pos
    f = fw[ans]; posm = (f >= 0) & (pos == f); negm = (f < 0) | (pos < f)
    lb = np.digitize(np.log(np.maximum(P.ntok, 1)), edges)
    st = np.minimum(pos, 9) * 10 + lb
    return posm, negm, st


def sauc(x, posm, negm, st, min_n=5):
    tot = w = 0.0
    for s in np.unique(st[posm]):
        p = posm & (st == s); q = negm & (st == s); a, b = p.sum(), q.sum()
        if a < min_n or b < min_n: continue
        r = rankdata(np.r_[x[p], x[q]]); tot += a * (r[:a].sum() - a * (a + 1) / 2) / (a * b); w += a
    return tot / w if w else np.nan


def main():
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json'))
    out = {'cands': CANDS, 'syn': {}, 'real': {}}
    names = None
    for bench in ('processbench', 'prmbench'):
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        edges = np.quantile(np.log(np.maximum(C.ntok, 1)), [1 / 3, 2 / 3])      # label-free, from the real pool
        names = names or None
        pools = {V: SD.load_pool(W, bench, V, split, gold, labels) for V in SYN}
        for V, P in pools.items():
            P = P.subset(P.side == 'dev'); fw = first_wrong(P); m = strata(P, fw, edges)
            out['syn'][f'{bench}/{V}'] = {'n_answers': int(P.n), 'auc': [[sauc(SD.candidate(P, c, r), *m) for r in CANDS] for c in range(11)]}
        for side in ('dev', 'test'):
            P = C.subset(C.side == side); fw = first_wrong(P); m = strata(P, fw, edges)
            res = [[sauc(SD.candidate(P, c, r), *m) for r in CANDS] for c in range(11)]
            step5 = [sauc(P.step5[:, j], *m) for j in range(P.step5.shape[1])]
            out['real'][f'{bench}/{side}'] = {'n_answers': int(P.n), 'n_wrong': int((fw >= 0).sum()), 'auc': res, 'step5': step5}
    F = np.load(W / 'steps/STEPS_processbench_C.npz')
    out['tok_names'] = list(map(str, F['tok_names'])); out['step_names'] = list(map(str, F['step_names']))
    json.dump(out, open(HERE / 'CALIB.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

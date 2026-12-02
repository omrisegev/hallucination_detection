"""Stage B1: the 200 stability refits of SynCal's head-2 procedure and of C's procedure, frozen before any scoring.
DEV SIDE ONLY. No label array is loaded: the label loaders are replaced by functions that raise.

Usage:  .venv/bin/python -B stageB1_stability.py <processbench|prmbench>
Writes FROZEN_<bench>_stability.npz (exclusive create) and B1_STABILITY_<bench>.json.
"""
import sys

import numpy as np

import lib

P, G, L = lib.P, lib.G, lib.L


def forbid(*args, **kwargs):
    raise RuntimeError('Stage B1 must not read a correctness field')


lib.labels = forbid
P.load_dev = forbid
lib.C.labels = forbid


def run(bench):
    t = lib.Timer()
    f = lib.features(bench)
    n, m = lib.N_OUTER, f.off[-1]
    flags = {name: np.zeros((n, m), bool) for name in ('syncal', 'C')}
    weights = {name: np.zeros((n, 16)) for name in ('syncal', 'C')}
    parts = {name: [] for name in ('syncal', 'C')}
    deltas = np.zeros((n, 3))
    ties = np.zeros((n, 2), bool)
    step0 = np.zeros((n, 2), int)
    rng = np.random.default_rng(lib.SEED_STABILITY)
    for b in range(n):
        _, inst, rows, off_b = lib.group_bootstrap(f.group, f.off, rng)
        raw_b, act_b = f.raw[rows], f.act[rows]
        rg_b, x2_b = lib.rankgauss(raw_b, act_b)
        s1_b = P.head1_score(raw_b, act_b, off_b)
        pos_b = lib.positions(off_b)
        x2_full = rg_b(f.raw, f.act)
        free = lib.fit_free(x2_b, s1_b)
        inner = lib.bootstrap_partitions(raw_b, act_b, off_b, inst, lib.N_INNER, lib.SEED_STABILITY * 1000 + b)
        part_b = lib.consensus(inner).part
        deltas[b] = lib.trio_deltas(x2_b, pos_b)
        fc = lib.fit_partition(lib.center_trio(x2_b, pos_b == 0, deltas[b]), s1_b, part_b)
        for j, (name, score, w, part) in enumerate((('syncal', x2_full @ free.w2, free.w2, free.part),
                                                     ('C', lib.center_trio(x2_full, f.pos == 0, deltas[b]) @ fc.w2,
                                                      fc.w2, part_b))):
            _, fl, info = G.transfer(bench, f.gap, score, f.k, f.off)
            flags[name][b], weights[name][b], ties[b, j] = fl, w, info['tie']
            parts[name].append(P.pstr(part))
            step0[b, j] = int((L.pb_predict(fl, f.off) == 0).sum())
        if b % 25 == 0:
            print(bench, b, t(), 's', parts['syncal'][-1], '|', parts['C'][-1], flush=True)
    path = lib.HERE / f'FROZEN_{bench}_stability.npz'
    with path.open('xb') as handle:
        np.savez_compressed(handle, uids=f.uids, off=f.off, flags_syncal=flags['syncal'], flags_C=flags['C'],
                            w2_syncal=weights['syncal'], w2_C=weights['C'], part_syncal=np.array(parts['syncal']),
                            part_C=np.array(parts['C']), trio_deltas=deltas, tie=ties, step0_first_flags=step0)
    assert lib.LABELS_READ == []
    out = dict(draws=n, inner=lib.N_INNER, seed=lib.SEED_STABILITY, frozen_sha256=lib.sha(path), seconds=t(),
               ties=int(ties.sum()), labels_read=False,
               partition_frequencies={name: sorted(((p, parts[name].count(p)) for p in set(parts[name])),
                                                   key=lambda kv: -kv[1]) for name in parts},
               step0_first_flags_median={'syncal': float(np.median(step0[:, 0])), 'C': float(np.median(step0[:, 1]))},
               trio_deltas_median=np.median(deltas, 0).tolist())
    lib.save(lib.HERE / f'B1_STABILITY_{bench}.json', out)
    print(bench, 'stability frozen', out['frozen_sha256'][:16], out['seconds'], 's', flush=True)


if __name__ == '__main__':
    run(sys.argv[1])

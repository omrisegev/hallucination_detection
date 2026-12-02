"""Stage B1: fit every arm label-free and freeze its scores and flags. DEV SIDE ONLY. No label array is loaded:
the label loaders are replaced by functions that raise before anything runs.

Usage:  .venv/bin/python -B stageB1_arms.py <processbench|prmbench>
Writes FROZEN_<bench>_dev.npz (exclusive create) and B1_ARMS_<bench>.json.
"""
import sys

import numpy as np

import lib

P, G, L, A = lib.P, lib.G, lib.L, lib.A


def forbid(*args, **kwargs):
    raise RuntimeError('Stage B1 must not read a correctness field')


lib.labels = forbid
P.load_dev = forbid
lib.C.labels = forbid

SYNCAL_PART = {'processbench': P.canon([[0, 3], [1, 4, 5], [2, 11, 12], [6, 7, 8, 10], [9], [13, 14, 15]]),
               'prmbench': P.canon([[0, 2, 3, 4], [1, 5, 10], [6, 7, 8], [9], [11, 12], [13, 14, 15]])}
STAGE_A_S2_STEP0 = {'processbench': 176, 'prmbench': 81}     # stageA_step0_rules.json, S2 cols_trio


def step0_first(flags, off):
    return int((L.pb_predict(flags, off) == 0).sum())


def operate(bench, f, score):
    tau, flags, info = G.transfer(bench, f.gap, score, f.k, f.off)
    assert info['achieved'] == f.k and not (flags & ~f.gap).any()
    return tau, flags, info


def run(bench):
    t = lib.Timer()
    f = lib.features(bench)
    rg0, x2 = lib.rankgauss(f.raw, f.act)
    assert float(np.abs(x2 - f.z['head2_input']).max()) < 1e-12
    design = lib.load_json(lib.HERE / 'stageA_design.json')[bench]

    # 1. consensus partition (uncentered input), recomputed and checked against Stage A
    parts = lib.bootstrap_partitions(f.raw, f.act, f.off, f.group, lib.B_CONSENSUS, lib.SEED_CONSENSUS[bench])
    cons = lib.consensus(parts)
    assert P.pstr(cons.part) == design['consensus'] and cons.share == design['share_of_resamples_equal_to_consensus']

    # 2. trio step-0 term on the head-2 input
    deltas = lib.trio_deltas(x2, f.pos)
    x2c = lib.center_trio(x2, f.pos == 0, deltas)

    # 3. arms
    fits = {}
    fits['C'] = lib.fit_partition(x2c, f.s1, cons.part)
    fits['S1'] = lib.fit_partition(x2, f.s1, cons.part)
    arms = {'C': dict(score=fits['C'].s2, w2=fits['C'].w2, part=cons.part, residual=fits['C'].residual),
            'S1': dict(score=fits['S1'].s2, w2=fits['S1'].w2, part=cons.part, residual=fits['S1'].residual),
            'S2': dict(score=x2c @ f.z['weights2'], w2=np.asarray(f.z['weights2'], float), part=SYNCAL_PART[bench])}
    for name, inp in (('R3', x2c), ('R3b', x2)):
        m = lib.fit_mean(inp, f.s1)
        arms[name] = dict(score=m.s2, w2=m.w2, part=None)
    for name, where in (('P1_last', f.last), ('P1_step1', f.pos == 1)):
        fp = lib.fit_partition(lib.center_trio(x2, where, deltas), f.s1, cons.part)
        arms[name] = dict(score=fp.s2, w2=fp.w2, part=cons.part)
    random_parts = lib.random_partitions(cons.part)
    for i, rp in enumerate(random_parts):
        fp = lib.fit_partition(x2c, f.s1, rp)
        arms[f'P2_{i:02d}'] = dict(score=fp.s2, w2=fp.w2, part=rp)
    for s in lib.P3_SEEDS:
        _, x2n = lib.rankgauss(lib.trio_noise(f.raw, s), f.act)
        dn = lib.trio_deltas(x2n, f.pos)
        fp = lib.fit_partition(lib.center_trio(x2n, f.pos == 0, dn), f.s1, cons.part)
        arms[f'P3_{s}'] = dict(score=fp.s2, w2=fp.w2, part=cons.part, deltas=dn)

    arrays = dict(uids=f.uids, off=f.off, gap=f.gap, flags_R1=f.syn, score_R1=f.z['score2'],
                  flags_R2=f.fz['corrected_global'].astype(bool), score_R2=f.fz['score_corrected'])
    record = dict(k=f.k, consensus=dict(partition=P.pstr(cons.part), rule=cons.rule, share=cons.share,
                                        margin=cons.margin),
                  trio_deltas=dict(zip(('chosen_surprisal', 'realized_z', 'realized_drv'), deltas.tolist())),
                  arms={}, secondary={}, cross_fit={})
    for name in ('R1', 'R2'):
        record['arms'][name] = dict(step0_first_flags=step0_first(arrays[f'flags_{name}'], f.off),
                                    flagged_steps=int(arrays[f'flags_{name}'].sum()))
    record['arms']['R1']['tau'] = lib.TAU[bench]
    for name, a in arms.items():
        tau, flags, info = operate(bench, f, a['score'])
        arrays[f'score_{name}'], arrays[f'flags_{name}'] = a['score'], flags
        rec = dict(tau=tau, tie=info['tie'], step0_first_flags=step0_first(flags, f.off), flagged_steps=int(flags.sum()),
                   w2=np.round(a['w2'], 6).tolist(), partition=None if a['part'] is None else P.pstr(a['part']))
        if 'residual' in a:
            rec['residual'] = a['residual']
        if 'deltas' in a:
            rec['trio_deltas'] = a['deltas'].tolist()
        record['arms'][name] = rec
    assert record['arms']['S2']['step0_first_flags'] == STAGE_A_S2_STEP0[bench], record['arms']['S2']
    if bench == 'prmbench':     # consensus = SynCal's partition: S1 reproduces SynCal exactly
        assert np.array_equal(arrays['flags_S1'], f.syn)

    # secondary operating point: rule C's calibration on the archived prefixes, the same deltas at prefix position 0
    ps = lib.pseudo(bench)
    kn = ps.known
    x2p = rg0(kn['raw'], kn['act'])
    x2pc = lib.center_trio(x2p, ps.pos == 0, deltas)
    for name, inp in (('C', x2pc), ('S1', x2p), ('S2', x2pc)):
        cal = A.calibrate(bench, ps.gap, inp @ arms[name]['w2'], kn)
        flags = f.gap & (arms[name]['score'] > cal['tau'])
        arrays[f'flags_{name}_recal'] = flags
        record['secondary'][name] = dict(tau=cal['tau'], beta=cal['beta'], step0_first_flags=step0_first(flags, f.off),
                                         units=G.syncal_count(bench, flags, f.off), flagged_steps=int(flags.sum()))

    # cross-fitted secondary (2 folds by question group)
    fold_a = lib.cross_folds(f.group)
    for name in ('C', 'S1', 'SynCal'):
        arrays[f'score_{name}_xfit'] = np.full(f.off[-1], np.nan)
        arrays[f'flags_{name}_xfit'] = np.zeros(f.off[-1], bool)
    for i, held in enumerate((fold_a, ~fold_a)):
        a_tr, rows_tr, off_tr = lib.subset_answers(f.off, ~held)
        a_ho, rows_ho, off_ho = lib.subset_answers(f.off, held)
        rg_tr, x2_tr = lib.rankgauss(f.raw[rows_tr], f.act[rows_tr])
        pos_tr, pos_ho = lib.positions(off_tr), lib.positions(off_ho)
        cons_tr = lib.consensus(lib.bootstrap_partitions(f.raw[rows_tr], f.act[rows_tr], off_tr, f.group[a_tr],
                                                         lib.B_CONSENSUS, lib.SEED_CROSS * 10 + i)).part
        d_tr = lib.trio_deltas(x2_tr, pos_tr)
        s1_tr = f.s1[rows_tr]
        fc = lib.fit_partition(lib.center_trio(x2_tr, pos_tr == 0, d_tr), s1_tr, cons_tr)
        f1 = lib.fit_partition(x2_tr, s1_tr, cons_tr)
        fs = lib.fit_free(x2_tr, s1_tr)
        x2_ho = rg_tr(f.raw[rows_ho], f.act[rows_ho])
        k_ho = G.syncal_count(bench, f.syn[rows_ho], off_ho)
        fold = dict(held_out='A' if i == 0 else 'B', n_held_answers=int(len(a_ho)), k=k_ho, consensus=P.pstr(cons_tr),
                    syncal_partition=P.pstr(fs.part), trio_deltas=d_tr.tolist(), arms={})
        for name, inp, w in (('C', lib.center_trio(x2_ho, pos_ho == 0, d_tr), fc.w2), ('S1', x2_ho, f1.w2),
                             ('SynCal', x2_ho, fs.w2)):
            s = inp @ w
            tau, flags, info = G.transfer(bench, f.gap[rows_ho], s, k_ho, off_ho)
            arrays[f'score_{name}_xfit'][rows_ho] = s
            arrays[f'flags_{name}_xfit'][rows_ho] = flags
            fold['arms'][name] = dict(tau=tau, tie=info['tie'], step0_first_flags=step0_first(flags, off_ho),
                                      w2=np.round(w, 6).tolist())
        record['cross_fit'][fold['held_out']] = fold
    arrays['fold_a'] = fold_a
    for name in ('C', 'S1', 'SynCal'):
        assert np.isfinite(arrays[f'score_{name}_xfit']).all()
        record['cross_fit'][f'{name}_step0_first_flags'] = step0_first(arrays[f'flags_{name}_xfit'], f.off)

    path = lib.HERE / f'FROZEN_{bench}_dev.npz'
    with path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)
    record.update(frozen_sha256=lib.sha(path), arrays=sorted(arrays), seconds=t())
    assert lib.LABELS_READ == []
    record['labels_read'] = False
    lib.save(lib.HERE / f'B1_ARMS_{bench}.json', record)
    print(bench, 'frozen', record['frozen_sha256'][:16], {n: r['step0_first_flags'] for n, r in record['arms'].items()
                                                         if not n.startswith('P2_')}, record['seconds'], 's', flush=True)


if __name__ == '__main__':
    run(sys.argv[1])

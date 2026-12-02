"""Stage A parity gates. DEV SIDE ONLY. No new arm is scored here.

Feature-only gates run first. Dev labels are loaded only at the end, and then only to score two existing reference
rows: frozen SynCal (R1) and the Step 534 recipe (R2). Writes stageA_parity.json. Run with  .venv/bin/python -B .
"""
import json

import numpy as np

import lib

P, G, L, A = lib.P, lib.G, lib.L, lib.A
SYNCAL_PART = {'processbench': P.canon([[0, 3], [1, 4, 5], [2, 11, 12], [6, 7, 8, 10], [9], [13, 14, 15]]),
               'prmbench': P.canon([[0, 2, 3, 4], [1, 5, 10], [6, 7, 8], [9], [11, 12], [13, 14, 15]])}
K4_PB = P.canon([[0, 1, 3, 4, 5], [2, 11, 12], [6, 7, 8, 9, 10], [13, 14, 15]])
RESIDUAL_PB = {'syncal': 25.88077, 'k4': 25.88464}                 # Step 535 README, fixed groups via the library
METRIC = {'processbench': dict(R1=43.636, R2=45.874), 'prmbench': dict(R1=68.910, R2=68.661)}
R2_PARTS = dict(opened=1143, exact=371, clean=375)                 # G.REPRODUCE (PB dev, corrected_global)
STEP535_BOOT = {'processbench': (20261202, 5), 'prmbench': (20261203, 3)}


def close(a, b, tol):
    err = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
    assert err <= tol, (err, tol)
    return err


def feature_gates(bench):
    t = lib.Timer()
    f = lib.features(bench)
    z, fz = f.z, f.fz
    rec = dict(n_answers=int(len(f.off) - 1), n_steps=int(f.off[-1]), n_groups=int(len(np.unique(f.group))), k=f.k)
    rg0, x2 = lib.rankgauss(f.raw, f.act)
    rec['x2_vs_head2_input'] = close(x2, z['head2_input'], 1e-12)
    rec['head1_vs_score1'] = close(P.head1_score(f.raw, f.act, f.off), z['score1'], 1e-9)
    assert np.array_equal(L.gap_flags(z['score1'], f.off), f.gap)
    rec['gap_reproduced'] = True

    free = lib.fit_free(x2, f.s1)
    rec['free_w2_vs_frozen'] = close(free.w2, z['weights2'], 1e-10)
    rec['free_s2_vs_frozen'] = close(free.s2, z['score2'], 1e-9)
    assert free.part == SYNCAL_PART[bench], P.pstr(free.part)
    assert np.array_equal(f.gap & (free.s2 > lib.TAU[bench]), f.syn)
    rec.update(free_partition=P.pstr(free.part), free_K=free.K, free_residual=free.residual,
               free_residual_gap_rel=free.diag.get('residual_gap_rel'), syncal_flags_reproduced=True)

    fixed = lib.fit_partition(x2, f.s1, SYNCAL_PART[bench])
    rec['fixed_syncal_w2_vs_free'] = close(fixed.w2, free.w2, 1e-12)
    rec['fixed_syncal_residual'] = fixed.residual
    assert abs(fixed.residual - free.residual) < 1e-9
    if bench == 'processbench':
        k4 = lib.fit_partition(x2, f.s1, K4_PB)
        rec['fixed_k4_residual'] = k4.residual
        assert abs(fixed.residual - RESIDUAL_PB['syncal']) < 5e-6 and abs(k4.residual - RESIDUAL_PB['k4']) < 5e-6

    # the Step 534 recipe's frozen arrays: sealed hash, and its flags recomputed from its frozen score
    sealed = json.loads((G.HERE / 'FREEZE.json').read_text())['benchmarks'][bench]['sides']['dev']
    assert lib.sha(G.HERE / f'FROZEN_{bench}_dev.npz') == sealed['sha256']
    tau_c, flags_c, info_c = G.transfer(bench, f.gap, fz['score_corrected'], f.k, f.off)
    assert np.array_equal(flags_c, fz['corrected_global'].astype(bool)) and not info_c['tie']
    assert abs(tau_c - sealed['thresholds']['corrected_global']) < 1e-12
    rec.update(r2_frozen_sha256_matches_freeze=True, r2_flags_recomputed=True, r2_tau=tau_c)

    # the matched-count operating point applied to SynCal's own score
    tau_k, flags_k, info_k = G.transfer(bench, f.gap, z['score2'], f.k, f.off)
    rec.update(r1_tau_matched_count=tau_k, r1_matched_count_tie=info_k['tie'],
               r1_matched_count_flags_equal_frozen=bool(np.array_equal(flags_k, f.syn)))

    # the prefix pseudo-benchmark that produced rule C's tau (DEC1 history_parity, through this folder's path)
    ps = lib.pseudo(bench)
    kn = ps.known
    assert np.array_equal(L.gap_flags(L.r0_cols(kn['raw'], kn['act'], kn['off']) @ z['weights1'], kn['off']), ps.gap)
    pseudo_sg = rg0(kn['raw'], kn['act']) @ z['weights2']
    rec['pseudo_sg_vs_archive'] = close(pseudo_sg, ps.archive['pseudo_sg'], 1e-9)
    cal = A.calibrate(bench, ps.gap, pseudo_sg, kn)
    rec['pseudo_tau_vs_frozen'] = close(cal['tau'], lib.TAU[bench], 1e-10)
    assert np.array_equal(f.gap & (z['score2'] > cal['tau']), f.syn)
    rec.update(pseudo_pairs=int(kn['n_pairs']), pseudo_steps=int(kn['off'][-1]), pseudo_beta=cal['beta'],
               pseudo_reference_steps=cal['n_reference_steps'])

    # infrastructure: the bootstrap helper equals Step 535's, and reproduces its first refit partitions
    seed, n = STEP535_BOOT[bench]
    rows_535 = [json.loads(line) for _, line in zip(range(n), (P.OUT / f'bootstrap_{bench}.jsonl').open())]
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed)
    for b in range(n):
        a1, rows1, off1 = P.group_bootstrap_rows(f.group, f.off, r1)
        a2, inst, rows2, off2 = lib.group_bootstrap(f.group, f.off, r2)
        assert np.array_equal(a1, a2) and np.array_equal(rows1, rows2) and np.array_equal(off1, off2)
        assert len(np.unique(inst)) == len(np.unique(f.group))
        _, xb = lib.rankgauss(f.raw[rows2], f.act[rows2])
        part, _, _ = lib.free_partition(xb)
        assert P.pstr(part) == rows_535[b]['part'], (b, P.pstr(part), rows_535[b]['part'])
    rec['step535_bootstrap_partitions_reproduced'] = n

    # infrastructure self-tests (feature-only)
    rp = lib.random_partitions(SYNCAL_PART[bench])
    assert len(set(rp)) == lib.N_P2 and SYNCAL_PART[bench] not in rp
    assert all(sorted(map(len, p)) == sorted(map(len, SYNCAL_PART[bench])) for p in rp)
    assert all(sorted(i for g in p for i in g) == list(range(16)) for p in rp)
    noisy = lib.trio_noise(f.raw, 0)
    other = [j for j in range(16) if j not in lib.TRIO]
    assert np.array_equal(noisy[:, other], f.raw[:, other]) and not np.allclose(noisy[:, list(lib.TRIO)], f.raw[:, list(lib.TRIO)])
    fold_a = lib.cross_folds(f.group)
    assert not set(f.group[fold_a]) & set(f.group[~fold_a])
    rec['cross_fold_answers'] = [int(fold_a.sum()), int((~fold_a).sum())]
    shifted = lib.shift(z['score2'], f.pos == 0, 1.0)
    assert np.array_equal(shifted != z['score2'], f.pos == 0)
    assert np.array_equal(f.pos[f.last], np.diff(f.off) - 1)
    assert lib.ari(SYNCAL_PART[bench], SYNCAL_PART[bench]) == 1.0
    if bench == 'processbench':
        rec['ari_syncal_vs_k4'] = lib.ari(SYNCAL_PART[bench], K4_PB)
    rec['seconds'] = t()
    return f, rec


def labelled_reference_gates(f, rec):
    """Score only the two existing reference rows (R1, R2)."""
    lab = lib.labels(f.bench)
    assert np.array_equal(lab.uids, f.uids) and np.array_equal(lab.off, f.off)
    b = lib.boot(lab)
    key = 'F1' if f.bench == 'processbench' else 'PRMScore'
    r1 = lib.score(lab, f.syn, b)
    r2 = lib.score(lab, f.fz['corrected_global'].astype(bool), b)
    _, flags_k, _ = G.transfer(f.bench, f.gap, f.z['score2'], f.k, f.off)
    r1k = lib.score(lab, flags_k, b)
    for name, value in (('R1', r1[key]), ('R2', r2[key])):
        assert abs(value - METRIC[f.bench][name]) < 5e-4, (name, value)
    assert abs(r1k[key] - METRIC[f.bench]['R1']) < 5e-4, r1k[key]
    if f.bench == 'processbench':
        assert P.pb_parts(f.fz['corrected_global'].astype(bool), lab) == R2_PARTS
    rec['labelled_reference_rows'] = dict(
        R1=r1[key], R1_at_matched_count=r1k[key], R2=r2[key], R2_vs_R1=lib.contrast(r2, r1, key),
        n_bootstrap_groups=int(len(b.u)))
    return rec


def main():
    out = {}
    feats = {}
    for bench in lib.BENCHES:
        feats[bench], out[bench] = feature_gates(bench)
        print(bench, 'feature gates PASS', flush=True)
    assert lib.LABELS_READ == [], lib.LABELS_READ
    for bench in lib.BENCHES:
        labelled_reference_gates(feats[bench], out[bench])
        print(bench, 'reference rows PASS', {k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in out[bench]['labelled_reference_rows'].items()
                                              if k != 'R2_vs_R1'}, flush=True)
    out['labels_read'] = list(lib.LABELS_READ)
    lib.save(lib.HERE / 'stageA_parity.json', out)
    print('Stage A parity: ALL PASS')


if __name__ == '__main__':
    main()

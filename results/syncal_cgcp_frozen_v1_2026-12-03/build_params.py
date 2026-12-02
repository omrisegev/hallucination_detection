"""Build PARAMS_<bench>.npz for SynCal-corrected-global-cp-v1 from the dev half. Run once; reads no correctness field.

The fitted quantities are exactly those of Step 534 (results/ssl_corrected_global_score_v1_2026-12-01):
  - SynCal's frozen head weights (weights1, weights2) and threshold tau, from the dev replay's feature keys;
  - the RankGauss reference of the original 16 channels (dev steps);
  - the position table of the three surprise channels (per-position median of the answer-z on dev, positions capped
    at 9), checked against the transferred TABLES.json;
  - the L-SML weights of the corrected global score, fitted on the corrected dev matrix through Step 534's own
    fit_maps (the snapshot L-SML), checked bitwise against Step 534's frozen dev corrected score.

This script loads Step 534's code (and through it several folders that git does not track) only to fit the L-SML
weights and to read the replay's feature keys. recipe.py, which applies the frozen parameters, needs none of it.

Run:  .venv/bin/python -B results/syncal_cgcp_frozen_v1_2026-12-03/build_params.py
"""
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import recipe as F  # noqa: E402

STEP534 = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
DIAG = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26'
STEPS = DIAG / 'inputs/steps'
SPLIT = DIAG / 'inputs/metadata/SPLIT.json'
TABLES = ROOT / 'local_cache/rz_bundle_a424b15d/frozen/token_level/TABLES.json'
TABLES_MD5 = '82005aae5d45d886774717b5c6a9cc54'
SHORT = dict(chosen_surprisal='cs', realized_z='rz', realized_drv='rd')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M = load('step534_run', STEP534 / 'run.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha_lf(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def side_pool(bench, side):
    split = json.loads(SPLIT.read_text())[bench]
    with np.load(STEPS / f'STEPS_{bench}_C.npz', allow_pickle=False) as s:
        uids, offsets, nonempty = s['uids'].astype(str), s['offsets'], s['nonempty']
        stats, step5, act = s['stats'], s['step5'], s['digit_active']
    answers = np.array([split[u][1] == side for u in uids])
    return F.pool(bench, offsets, nonempty, stats, step5, act, answers), uids[answers]


def code_manifest():
    out = {}
    for module in list(sys.modules.values()):
        f = getattr(module, '__file__', None)
        if not f:
            continue
        p = Path(f).resolve()
        if p.suffix == '.py' and p.is_file() and ROOT in p.parents and '.venv' not in p.parts:
            out[str(p.relative_to(ROOT))] = file_sha_lf(p)
    return dict(sorted(out.items()))


def main():
    assert hashlib.md5(TABLES.read_bytes(), usedforsecurity=False).hexdigest() == TABLES_MD5
    reference = json.loads(TABLES.read_text())
    summary = dict(recipe_id=F.RECIPE_ID, scope='dev half only; no correctness field read', benchmarks={})
    for bench in F.BENCHES:
        target = HERE / f'PARAMS_{bench}.npz'
        assert not target.exists(), f'{target.name} exists: the parameters are frozen'
        z = M.Phase.features(bench)                                    # replay FEATURE_KEYS only
        p, uids = side_pool(bench, 'dev')
        off, act = p['off'], p['act']
        assert np.array_equal(uids, z['uids'].astype(str)) and np.array_equal(off, z['off'])
        assert np.array_equal(act, z['act'].astype(bool))
        raw = F.readout(p)
        np.testing.assert_array_equal(raw, z['raw'])

        # SynCal, unchanged: head 1 GAP and the original global score reproduce the replay's frozen dev flags.
        s1 = F.r0_cols(raw, act, off) @ z['weights1']
        gap = F.gap_flags(s1, off)
        assert np.array_equal(gap, z['flags_gap'].astype(bool)), 'GAP does not reproduce the frozen SynCal dev flags'
        refs0 = F.rankgauss_refs(raw, act)
        g0 = F.rankgauss(raw, act, refs0)
        np.testing.assert_allclose(g0, z['head2_input'], atol=1e-12, rtol=0)
        syncal = gap & (g0 @ z['weights2'] > M.TAU[bench])
        assert np.array_equal(syncal, z['flags_final'].astype(bool)), 'SynCal does not reproduce its frozen dev flags'

        # Change 1: the position table, checked against the transferred TABLES.json.
        table = F.position_table(raw, off)
        for name, short in SHORT.items():
            expected = {int(k): v for k, v in reference[f'{bench}/dev/T1_pos_median'][short].items()}
            assert table[name].keys() == expected.keys(), name
            np.testing.assert_allclose([table[name][k] for k in expected], [expected[k] for k in expected],
                                       atol=1e-10, rtol=0)
        corrected = F.center_trio(raw, off, table)

        # The corrected global score: Step 534's own fit, then a bitwise check against its frozen dev score.
        rg = M.L.RankGauss(corrected, act)
        (s1c, s2c), (w1c, w2c), (m1c, m2c) = M.Phase.fit_maps(M.L.r0_cols(corrected, act, off), rg(corrected, act), 'lsml')
        fit = M.fit_maps(corrected, act, off, 'lsml')
        assert np.array_equal(fit.s2, s2c) and np.array_equal(fit.w2, np.asarray(w2c))
        with np.load(STEP534 / f'FROZEN_{bench}_dev.npz', allow_pickle=False) as frozen:
            np.testing.assert_array_equal(fit.s2, frozen['score_corrected'])
        refsc = F.rankgauss_refs(corrected, act)
        for j in range(16):
            np.testing.assert_array_equal(refsc[j], rg.ref[j])
            if F.N16[j] not in F.TRIO:
                np.testing.assert_array_equal(refsc[j], refs0[j])
        linear = F.rankgauss(corrected, act, refsc) @ fit.w2
        rel = float(np.abs(linear - fit.s2).max() / np.abs(fit.s2).max())
        assert rel < 1e-8, rel

        arrays = dict(bench=np.array(bench), tau=np.array(float(M.TAU[bench])), weights1=np.asarray(z['weights1'], float),
                      weights2=np.asarray(z['weights2'], float), weights_corrected=np.asarray(fit.w2, float))
        for name in F.TRIO:
            values, present = np.zeros(F.CAP + 1), np.zeros(F.CAP + 1, bool)
            for k, v in table[name].items():
                values[k], present[k] = v, True
            arrays[f'table_{name}'], arrays[f'table_{name}_present'] = values, present
        for j in range(16):
            arrays[f'ref_original_{j}'] = refs0[j]
        for name, j in F.TRIO.items():
            arrays[f'ref_corrected_{j}'] = refsc[j]
        with target.open('xb') as handle:
            np.savez_compressed(handle, **arrays)
        loaded = F.load_params(target)
        assert loaded['table'] == table and np.array_equal(loaded['weights_corrected'], fit.w2)
        assert all(np.array_equal(a, b) for a, b in zip(loaded['refs_corrected'], refsc))

        summary['benchmarks'][bench] = dict(
            params=target.name, params_sha256=sha(target), dev_answers=len(off) - 1, dev_steps=int(off[-1]),
            tau=float(M.TAU[bench]),
            weights1=dict(zip(F.N16, np.round(z['weights1'], 6).tolist())),
            weights2=dict(zip(F.N16, np.round(z['weights2'], 6).tolist())),
            weights_corrected=dict(zip(F.N16, np.round(fit.w2, 6).tolist())),
            lsml_corrected=dict(K=m2c['K'], groups=[[F.N16[i] for i in g] for g in m2c['groups']],
                                dropped=m2c['dropped']),
            position_table={name: {str(k): round(v, 6) for k, v in t.items()} for name, t in table.items()},
            reference_sizes=dict(original=[len(r) for r in refs0], corrected_trio=[len(refsc[j]) for j in F.TRIO.values()]),
            checks=['full STEPS dev readout equals the replay raw matrix',
                    'SynCal GAP and final dev flags reproduced from weights1, weights2, tau',
                    'RankGauss of the dev raw matrix equals the replay head-2 input (1e-12)',
                    'position table equals TABLES.json T1_pos_median (1e-10)',
                    "corrected L-SML score bitwise equal to Step 534's frozen dev score_corrected",
                    f'linear map reproduces the L-SML score (max relative error {rel:.2e})'])
        print(bench, 'K =', m2c['K'], 'groups =', summary['benchmarks'][bench]['lsml_corrected']['groups'], flush=True)

    record = audit.report(ROOT)
    assert not record['label_files_opened'] and not record['label_keys_read'], record
    summary['audit'] = dict(label_files_opened=record['label_files_opened'], label_keys_read=record['label_keys_read'],
                            npz_keys_read=record['npz_keys_read'], repo_files_opened=record['repo_files_opened'])
    summary['inputs_sha256'] = {str(Path(p).relative_to(ROOT)): sha(p) for p in
                                [SPLIT, TABLES, STEP534 / 'run.py', STEP534 / 'FREEZE.json',
                                 *[STEPS / f'STEPS_{b}_C.npz' for b in F.BENCHES],
                                 *[STEP534 / f'FROZEN_{b}_dev.npz' for b in F.BENCHES],
                                 *[DIAG / 'replay' / f'{b}_dev.npz' for b in F.BENCHES]]}
    summary['code_sha256_lf'] = code_manifest()
    summary['environment'] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    with (HERE / 'PARAMS.json').open('x', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=1, allow_nan=False)
        handle.write('\n')
    print('PARAMS written; no correctness field read')


if __name__ == '__main__':
    main()

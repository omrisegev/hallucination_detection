"""Corrected global score at SynCal's operating point. Follows PROTOCOL.md in this directory (tag corrected-global-stage0).

  predict          Stage 0. Copies the a424b15d bundle out of /private/tmp, runs every parity check, and freezes the
                   predictions of every arm on dev and test. Reads no correctness field (no lab / err / keep, no gold).
  evaluate --side dev   Stage 1. Scores the frozen dev predictions with dev labels.

Run with the main venv and -B:  .venv/bin/python -B results/ssl_corrected_global_score_v1_2026-12-01/run.py predict
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = ROOT / 'results'
DEC1 = RESULTS / 'ssl_position_recalibration_dev_v1_2026-12-01'
REVIEW = RESULTS / 'claude_review_codex_integration_2026-12-01'
HOLDOUT = RESULTS / 'ssl_pb_change_point_fallback_holdout_2026-11-30'
CP_SOURCE = RESULTS / 'ssl_pb_change_point_anchor_dev_v1_2026-11-30' / 'run.py'
SYNCAL_OUT = RESULTS / 'ssl_step_threshold_v1' / 'out'
DIAG = RESULTS / 'ssl_feature_diagnostics_v1_2026-11-26'
FULL_STEPS = DIAG / 'inputs' / 'steps'
FULL_SPLIT = DIAG / 'inputs' / 'metadata' / 'SPLIT.json'
TMP_BUNDLE = Path('/private/tmp/rz-planning.MljJwP')
BUNDLE = ROOT / 'local_cache' / 'rz_bundle_a424b15d'
PROTOCOL_SHA256 = 'd65af40b311e72bed2cbfd2fa5cc03fb734bd6318d00302524468e7b00dc0dc6'
TAU = {'processbench': 1.4023637527655426, 'prmbench': 2.035306788637433}
TEST_FILES = {'processbench': SYNCAL_OUT / 'PHASE1_TEST_FLAGS.npz', 'prmbench': SYNCAL_OUT / 'PRMB_PHASE1_TEST_FLAGS.npz'}
TEST_SIZES = {'processbench': (1705, 12994), 'prmbench': (3470, 46610)}
SEED, DRAWS, RECAL_DRAWS = 20261118, 2000, 200
ARMS = ('syncal_frozen', 'corrected_global', 'corrected_global_change_point', 'syncal_change_point',
        'corrected_global_mean')
DEV_ONLY = ('token_corrected_global', 'corrected_global_recalibrated')
REPRODUCE = dict(opened=1143, f1=45.87, exact=371, clean=375)   # PB dev, corrected_global (review folder)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


R = load('recalibration_run', DEC1 / 'run.py')
Pos, Phase, A, L, D, RA = R.Pos, R.Phase, R.A, R.L, R.D, R.RA
CP = load('change_point_source', CP_SOURCE)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=1, allow_nan=False)
        handle.write('\n')


def ensure_bundle():
    """Durable copy of the transfer bundle, verified against the hashes sealed by the Dec 1 run."""
    sealed = json.loads((DEC1 / 'FREEZE.json').read_text())['sources_sha256']
    prefix = str(TMP_BUNDLE) + '/'
    expected = {path[len(prefix):]: value for path, value in sealed.items() if path.startswith(prefix)}
    assert len(expected) >= 20, len(expected)
    if not BUNDLE.exists():
        shutil.copytree(TMP_BUNDLE, BUNDLE)
    for relative, value in expected.items():
        assert sha(BUNDLE / relative) == value, relative
    return expected


def counts(flags, off):
    return np.add.reduceat(flags.astype(int), off[:-1])


def answer_max(gap, score, off):
    values = np.full(len(off) - 1, -np.inf)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        assert gap[a:b].any(), 'every answer has at least one GAP candidate'
        values[i] = score[a:b][gap[a:b]].max()
    return values


def transfer(bench, gap, score, k, off):
    """Midpoint between the k-th and (k+1)-th largest unit values (protocol item 5). No labels."""
    values = answer_max(gap, score, off) if bench == 'processbench' else score[gap]
    ordered = np.sort(values)[::-1]
    tau = float((ordered[k - 1] + ordered[k]) / 2)
    flags = gap & (score > tau)
    achieved = int((counts(flags, off) > 0).sum()) if bench == 'processbench' else int(flags.sum())
    return tau, flags, dict(k=int(k), achieved=achieved, tie=bool(ordered[k - 1] == ordered[k]))


def syncal_count(bench, flags, off):
    return int((counts(flags, off) > 0).sum()) if bench == 'processbench' else int(flags.sum())


def change_point_flags(kept, score, tau, off):
    """agentP1 V1 (CPG): add t* when it precedes the earliest kept flag and passes the arm's threshold."""
    out = kept.copy()
    for a, b in zip(off[:-1], off[1:]):
        flagged = np.flatnonzero(kept[a:b])
        if flagged.size == 0:
            continue
        t = CP.change_point(score[a:b])
        if t < flagged[0] and score[a + t] > tau:
            out[a + t] = True
    return out


def fit_maps(matrix, act, off, mode):
    rg = L.RankGauss(matrix, act)
    (s1, s2), (w1, w2), _ = Phase.fit_maps(L.r0_cols(matrix, act, off), rg(matrix, act), mode)
    return SimpleNamespace(rg=rg, w2=np.asarray(w2), s2=s2)


def full_pool(bench, side):
    split = json.loads(FULL_SPLIT.read_text())[bench]
    with np.load(FULL_STEPS / f'STEPS_{bench}_C.npz', allow_pickle=False) as steps:
        uids, offsets = steps['uids'].astype(str), steps['offsets']
        nonempty = steps['nonempty'].astype(bool)
        stats, step5, act = steps['stats'], steps['step5'], steps['digit_active']
    keep = nonempty if bench == 'processbench' else np.ones_like(nonempty)
    answers = np.array([split[uid][1] == side for uid in uids])
    lengths = np.diff(offsets)
    assert np.all(lengths > 0)
    steps_mask = np.repeat(answers, lengths) & keep
    off = np.r_[0, np.cumsum(counts(keep, offsets)[answers])]
    pool = SimpleNamespace(bench=bench, off=off, nonempty=nonempty[steps_mask], hard=stats[steps_mask].astype(float),
                           step5=step5[steps_mask].astype(float), act=act[steps_mask].astype(bool),
                           pos=np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off)))
    groups = np.array([split[uid][0] for uid in uids[answers]])
    return pool, uids[answers], groups


def recalibrated_tau(bench, known, pseudo_gap, pseudo_global):
    n = known['n_pairs']
    parents = np.asarray(known['parent'][:n]).astype(str)
    unique, inverse = np.unique(parents, return_inverse=True)
    members = [np.flatnonzero(inverse == j) for j in range(len(unique))]
    rng = np.random.default_rng(SEED)
    taus = []
    for _ in range(RECAL_DRAWS):
        ids = np.concatenate([members[j] for j in rng.integers(0, len(unique), len(unique))])
        subset, rows = Phase.slice_pairs(known, ids)
        taus.append(A.calibrate(bench, pseudo_gap[rows], pseudo_global[rows], subset)['tau'])
    taus = np.array(taus)
    return float(np.median(taus)), dict(draws=RECAL_DRAWS, seed=SEED, p05=float(np.quantile(taus, .05)),
                                        p95=float(np.quantile(taus, .95)))


def predict():
    assert not (HERE / 'FREEZE.json').exists(), 'Stage 0 already ran'
    assert sha(HERE / 'PROTOCOL.md') == PROTOCOL_SHA256, 'PROTOCOL.md changed after approval'
    bundle_hashes = ensure_bundle()
    tag = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'corrected-global-stage0^{commit}'],
                         capture_output=True, text=True, check=True).stdout.strip()
    split_dev = Pos.read_json(Pos.REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json')
    reference = Pos.read_json(BUNDLE / 'frozen/token_level/TABLES.json')
    Pos.check_transfer(BUNDLE / 'frozen/token_level/TABLES.json', Pos.TABLE_MD5)
    manifest = R.hashed_manifest(BUNDLE / 'tok_v3v4')
    freeze = dict(scope='Stage 0: predictions frozen before any correctness field was read', protocol_sha256=PROTOCOL_SHA256,
                  stage0_commit=tag, script_sha256=sha(Path(__file__)), dev_labels_read=False, test_labels_read=False,
                  bundle={k: v for k, v in sorted(bundle_hashes.items())}, benchmarks={})
    inputs = [FULL_SPLIT, DEC1 / 'run.py', DEC1 / 'FREEZE.json', CP_SOURCE, HOLDOUT / 'FROZEN_FLAGS.npz',
              REVIEW / 'processbench_arm_scores.npz', REVIEW / 'prmbench_arm_scores.npz']
    with TemporaryDirectory(prefix='corrected-global-') as parent:
        temporary = Path(parent)
        token_module, transform = Pos.load_transforms(BUNDLE / 'code.zip', temporary)
        for bench in Pos.SIZES:
            checks = []
            inputs += [FULL_STEPS / f'STEPS_{bench}_C.npz', TEST_FILES[bench], Pos.REPLAY / f'{bench}_dev.npz',
                       DEC1 / f'{bench}_PREDICTIONS.npz']
            z = Phase.features(bench)                      # FEATURE_KEYS only: no lab / err / keep
            original = Pos.replay_baseline(bench, {})      # asserts the frozen SynCal dev flags
            checks.append('SynCal dev flags reproduced (replay_baseline)')
            c_path = BUNDLE / 'tokens' / f'TOK_{bench}_C.npz'
            Pos.check_transfer(c_path, Pos.TOKEN_MD5[bench])
            dev_arms, tables = Pos.fit_corrections(bench, original, c_path, temporary, token_module, transform, reference)
            checks.append('position and token tables equal the transferred TABLES.json')
            known, archive, repaired, _, _ = R.synthetic(bench, z, split_dev, BUNDLE, BUNDLE / 'tok_v3v4', manifest,
                                                         temporary, token_module, tables['token_position'])
            R.history_parity(bench, z, known, archive, original)
            checks.append('historical SynCal tau reproduced from the synthetic pairs')
            off, act, gap0 = z['off'], z['act'], z['flags_gap'].astype(bool)
            s2_orig = z['head2_input'] @ z['weights2']
            np.testing.assert_allclose(s2_orig, z['score2'], atol=1e-12, rtol=0)
            steps_tab, token_tab = (tables['step_position'][name] for name in ('step_position', 'step_and_token_position'))
            step_matrix = R.center(dev_arms['step_position'], original.pool, steps_tab, transform)
            token_matrix = R.center(dev_arms['step_and_token_position'], original.pool, token_tab, transform)
            maps = dict(step=fit_maps(step_matrix, act, off, 'lsml'), mean=fit_maps(step_matrix, act, off, 'mean'),
                        token=fit_maps(token_matrix, act, off, 'lsml'))
            with np.load(REVIEW / f'{bench}_arm_scores.npz', allow_pickle=False) as review:
                np.testing.assert_allclose(maps['step'].s2, review['step_position_s2'], atol=1e-9, rtol=0)
                np.testing.assert_allclose(maps['token'].s2, review['step_and_token_position_s2'], atol=1e-9, rtol=0)
            checks.append('dev corrected global scores equal the review replay (sealed Dec 1 parity)')

            # Dev-only standalone calibration: original pseudo GAP, corrected global score on the Dec 1 prefixes.
            prefix_pool = SimpleNamespace(off=known['off'], pos=np.arange(known['off'][-1]) -
                                          np.repeat(known['off'][:-1], np.diff(known['off'])))
            pseudo_global = maps['step'].rg(R.center(repaired, prefix_pool, steps_tab, transform), known['act']) @ maps['step'].w2
            with np.load(DEC1 / f'{bench}_PREDICTIONS.npz', allow_pickle=False) as sealed:
                np.testing.assert_allclose(pseudo_global, sealed['step_position_pseudo_global'], atol=1e-9, rtol=0)
            checks.append('corrected pseudo global scores equal the Dec 1 sealed arrays')
            tau_recal, recal_info = recalibrated_tau(bench, known, archive['pseudo_flags'].astype(bool), pseudo_global)

            # Test side: dev-fitted maps and tables on the test raw features.
            dev_pool, dev_uids, _ = full_pool(bench, 'dev')
            assert np.array_equal(dev_uids, z['uids'].astype(str)) and np.array_equal(dev_pool.off, off)
            np.testing.assert_array_equal(D.readout(dev_pool), z['raw'])
            checks.append('full STEPS file sliced to dev reproduces the dev raw matrix')
            pool, uids, groups = full_pool(bench, 'test')
            assert (len(uids), int(pool.off[-1])) == TEST_SIZES[bench]
            raw = D.readout(pool)
            rg0 = L.RankGauss(z['raw'], act)
            np.testing.assert_allclose(rg0(z['raw'], act), z['head2_input'], atol=1e-12, rtol=0)
            s1_test = L.r0_cols(raw, pool.act, pool.off) @ z['weights1']
            s2_test = rg0(raw, pool.act) @ z['weights2']
            gap_test = L.gap_flags(s1_test, pool.off)
            with np.load(TEST_FILES[bench], allow_pickle=False) as saved:
                assert np.array_equal(uids, saved['uids'].astype(str))
                np.testing.assert_allclose(s1_test, saved['s0T'], atol=1e-9, rtol=0)
                np.testing.assert_allclose(s2_test, saved['sgT'], atol=1e-9, rtol=0)
                assert np.array_equal(gap_test, saved['f0'].astype(bool))
                syncal_test = gap_test & (s2_test > TAU[bench])
                assert np.array_equal(syncal_test, saved['flagsC'].astype(bool))
            checks.append('dev-fitted maps reproduce the archived SynCal test scores and flags')
            corrected_test = R.center(raw, pool, steps_tab, transform)
            step_test = maps['step'].rg(corrected_test, pool.act) @ maps['step'].w2
            mean_test = maps['mean'].rg(corrected_test, pool.act) @ maps['mean'].w2

            sides = dict(dev=dict(off=off, uids=z['uids'].astype(str), gap=gap0, syncal=z['flags_final'].astype(bool),
                                  original=s2_orig, step=maps['step'].s2, mean=maps['mean'].s2, token=maps['token'].s2),
                         test=dict(off=pool.off, uids=uids, gap=gap_test, syncal=syncal_test, original=s2_test,
                                   step=step_test, mean=mean_test))
            record = dict(checks=checks, recalibration=dict(tau=tau_recal, **recal_info), sides={})
            for side, s in sides.items():
                k = syncal_count(bench, s['syncal'], s['off'])
                arrays = dict(uids=s['uids'], off=s['off'], gap=s['gap'], score_original=s['original'],
                              score_corrected=s['step'], score_mean=s['mean'], syncal_frozen=s['syncal'])
                info = dict(k=k, thresholds=dict(syncal_frozen=TAU[bench]), transfer={})
                tau_c, flags_c, info['transfer']['corrected_global'] = transfer(bench, s['gap'], s['step'], k, s['off'])
                tau_m, flags_m, info['transfer']['corrected_global_mean'] = transfer(bench, s['gap'], s['mean'], k, s['off'])
                arrays['corrected_global'] = flags_c
                arrays['corrected_global_mean'] = flags_m
                arrays['corrected_global_change_point'] = change_point_flags(flags_c, s['step'], tau_c, s['off'])
                arrays['syncal_change_point'] = change_point_flags(s['syncal'], s['original'], TAU[bench], s['off'])
                info['thresholds'].update(corrected_global=tau_c, corrected_global_change_point=tau_c,
                                          syncal_change_point=TAU[bench], corrected_global_mean=tau_m)
                if side == 'dev':
                    arrays['score_token'] = s['token']
                    tau_t, arrays['token_corrected_global'], info['transfer']['token_corrected_global'] = transfer(
                        bench, s['gap'], s['token'], k, s['off'])
                    arrays['corrected_global_recalibrated'] = s['gap'] & (s['step'] > tau_recal)
                    info['thresholds'].update(token_corrected_global=tau_t, corrected_global_recalibrated=tau_recal)
                if bench == 'processbench' and side == 'test':
                    with np.load(HOLDOUT / 'FROZEN_FLAGS.npz', allow_pickle=False) as holdout:
                        assert np.array_equal(holdout['uids'].astype(str), s['uids'])
                        assert np.array_equal(L.pb_predict(arrays['syncal_change_point'], s['off']),
                                              L.pb_predict(holdout['change_point_alone'], holdout['offsets']))
                    checks.append('syncal_change_point reproduces the Nov 30 PB test predictions')
                for name in (*ARMS, *(DEV_ONLY if side == 'dev' else ())):
                    flags = arrays[name]
                    assert flags.shape == s['gap'].shape and not (flags & ~s['gap'] & (name != 'corrected_global_change_point')
                                                                  & (name != 'syncal_change_point')).any(), name
                info['units'] = {name: syncal_count(bench, arrays[name], s['off'])
                                 for name in (*ARMS, *(DEV_ONLY if side == 'dev' else ()))}
                path = HERE / f'FROZEN_{bench}_{side}.npz'
                with path.open('xb') as handle:
                    np.savez_compressed(handle, **arrays)
                info['sha256'] = sha(path)
                record['sides'][side] = info
            freeze['benchmarks'][bench] = record
            print(bench, json.dumps(record, default=float)[:1500], flush=True)
    freeze['inputs_sha256'] = {str(path.relative_to(ROOT)): sha(path) for path in dict.fromkeys(inputs)}
    save_json(HERE / 'FREEZE.json', freeze)
    print('Stage 0 complete: FREEZE.json written')


def answer_auc(score_max, positive):
    from scipy.stats import rankdata
    ranks = rankdata(score_max)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def evaluate(side):
    assert side == 'dev', 'Stage 2 (test) needs Omri\'s go-ahead and is not wired here yet'
    freeze = json.loads((HERE / 'FREEZE.json').read_text())
    assert freeze['script_sha256'] == sha(Path(__file__)) and sha(HERE / 'PROTOCOL.md') == PROTOCOL_SHA256
    sys.path.insert(0, str(REVIEW))
    from pbstats import pb_f1  # independent F1 implementation from the review folder
    result = dict(scope='Stage 1: dev, development evidence on already-inspected data', freeze_sha256=sha(HERE / 'FREEZE.json'),
                  benchmarks={})
    for bench, meta in freeze['benchmarks'].items():
        info = meta['sides']['dev']
        path = HERE / f'FROZEN_{bench}_dev.npz'
        assert sha(path) == info['sha256']
        frozen = np.load(path, allow_pickle=False)
        with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as labels:
            assert np.array_equal(labels['uids'].astype(str), frozen['uids']) and np.array_equal(labels['off'], frozen['off'])
            off = labels['off']
            data = SimpleNamespace(bench=bench, off=off, lab=labels['lab'], sub=labels['sub'],
                                   err=labels['err'].astype(bool), keep=labels['keep'].astype(bool))
            groups = labels['group']
        boot = Pos.Boot(groups, draws=DRAWS, seed=SEED)
        metric = 'F1' if bench == 'processbench' else 'PRMScore'
        names = (*ARMS, *DEV_ONLY)
        scores, arms, preds = {}, {}, {}
        for name in names:
            flags = frozen[name].astype(bool)
            preds[name] = L.pb_predict(flags, off)
            scores[name] = RA.score_flags(data, flags, boot.W, boot.gi, preds[name])
            arms[name] = RA.strip(scores[name])
            arms[name]['threshold'] = info['thresholds'][name] if name in info['thresholds'] else None
            if bench == 'processbench':
                error = data.lab >= 0
                arms[name]['exact'] = int((error & (preds[name] == data.lab)).sum())
                arms[name]['clean'] = int((~error & (preds[name] < 0)).sum())
                arms[name]['opened'] = int((preds[name] >= 0).sum())
                independent = pb_f1(preds[name], data.lab, data.sub)
                assert abs(independent - arms[name]['F1']) < 1e-9, (name, independent, arms[name]['F1'])
        contrasts = [('corrected_global', 'syncal_frozen'), ('corrected_global_change_point', 'corrected_global'),
                     ('corrected_global_change_point', 'syncal_change_point'), ('corrected_global', 'corrected_global_mean'),
                     ('syncal_change_point', 'syncal_frozen'), ('token_corrected_global', 'corrected_global'),
                     ('corrected_global_recalibrated', 'syncal_frozen')]
        deltas = {f'{a}_vs_{b}': RA.diff_ci(scores[a], scores[b], metric) for a, b in contrasts}
        extra = {}
        gap = frozen['gap'].astype(bool)
        if bench == 'processbench':
            error = data.lab >= 0
            for a, b in contrasts:
                rescued = error & (preds[a] == data.lab) & (preds[b] != data.lab)
                lost = error & (preds[b] == data.lab) & (preds[a] != data.lab)
                extra[f'{a}_vs_{b}'] = dict(rescued=int(rescued.sum()), lost=int(lost.sum()),
                                            rescued_by_gold_step=np.bincount(np.minimum(data.lab[rescued], 9), minlength=10).tolist(),
                                            lost_by_gold_step=np.bincount(np.minimum(data.lab[lost], 9), minlength=10).tolist())
            positive = error
        else:
            positive = counts(data.err, off) > 0
        auc = {key: answer_auc(answer_max(gap, frozen[key], off), positive)
               for key in ('score_original', 'score_corrected', 'score_mean', 'score_token')}
        if bench == 'processbench':
            c = arms['corrected_global']
            got = dict(opened=c['opened'], f1=round(c['F1'], 2), exact=c['exact'], clean=c['clean'])
            assert got == REPRODUCE, f'Stage 1 reproduction failed: {got} != {REPRODUCE}'
        result['benchmarks'][bench] = dict(metric=metric, n_answers=len(off) - 1, n_groups=len(boot.u), arms=arms,
                                           deltas=deltas, rescues=extra, answer_level_auc=auc)
        print(bench, {name: round(values[metric], 2) for name, values in arms.items()}, flush=True)
        print(bench, {key: (round(v['delta'], 2), [round(x, 2) for x in v['ci']]) for key, v in deltas.items()}, flush=True)
    save_json(HERE / 'RESULT_DEV.json', result)
    print('Stage 1 complete: RESULT_DEV.json written')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('predict')
    evaluate_args = commands.add_parser('evaluate')
    evaluate_args.add_argument('--side', choices=('dev', 'test'), required=True)
    args = parser.parse_args()
    predict() if args.command == 'predict' else evaluate(args.side)

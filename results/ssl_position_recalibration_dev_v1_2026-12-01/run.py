"""Run matched V3/V4 calibration on the real-dev representations, then score sealed flags."""

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PREVIOUS = RESULTS / 'ssl_position_correction_fixed_gate_dev_v1_2026-11-30'
PARTITION = RESULTS / 'ssl_synthetic_readout_dev_v1_2026-11-27' / 'phase1.py'
ARMS = ('syncal_frozen', 'original_recalibrated', 'step_position', 'step_and_token_position')
PANELS = ('evaluation', 'full_dev')
FAMILIES = ('V3', 'V4')


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Pos = local_module('fixed_gate_position', PREVIOUS / 'run.py')
Phase = local_module('readout_dev_phase', PARTITION)
A, L, D, RA = Phase.A, Phase.L, Phase.D, Phase.RA
assert Pos.L is L and Pos.D is D


def hashed_manifest(bundle):
    manifest = bundle / 'MANIFEST.md'
    lines = manifest.read_text().splitlines()
    rows = {}
    for line in lines:
        if line.startswith('| TOK_'):
            filename, answers, steps, tokens, *_, status, checksum = [x.strip() for x in line.strip('|').split('|')]
            assert status == 'PASS' and re.fullmatch('[a-f0-9]{64}', checksum)
            path = bundle / filename
            assert Pos.sha(path) == checksum, filename
            rows[filename] = (int(answers), int(steps), int(tokens))
    assert len(rows) == 4
    return rows


def moments(tok, token_module, table=None):
    cells = token_module.cells(tok)
    ex = tok.ex if table is None else tok.ex - np.asarray(table['excess'])[cells]
    total = np.bincount(tok.x_step, ex[tok.x_tok], minlength=tok.S)
    variance = np.bincount(tok.x_step, tok.ve[tok.x_tok], minlength=tok.S)
    n = tok.ntok
    single = total / np.sqrt(variance + token_module.FLOOR * n + (n == 0))
    return np.where(n > 0, single, np.nan)


def rz_prefix(values, despike):
    mask = np.isfinite(values)
    v = values[mask]
    result = np.zeros(len(values))
    if not len(v):
        return result
    sd = v.std()
    v = (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)
    if despike and len(v) > 1:
        v[0] = v[1:].mean()
        sd = v.std()
        v = (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)
    result[mask], result[~mask] = v, v.mean()
    return result


def token_columns(tok, pool, token_module, table):
    assert np.array_equal(tok.uids, pool.uids) and np.array_equal(tok.step_off, pool.off)
    assert np.array_equal(tok.nonempty, pool.nonempty)
    assert np.array_equal(tok.ntok, pool.ntok)
    raw_z, fixed_z = (moments(tok, token_module, config) for config in (None, table))
    cells = token_module.cells(tok)
    cs = token_module.step_top(tok, tok.cs - np.asarray(table['chosen_surprisal'])[cells])
    ref = D.readout(pool)
    for arr, col in ((tok.cs_base, 2), (tok.rz_base, 11), (tok.rd_base, 12)):
        np.testing.assert_allclose(arr[tok.nonempty], ref[tok.nonempty, col], atol=1e-5, rtol=0)
    full_rz = np.concatenate([rz_prefix(raw_z[a:b], True) for a, b in zip(pool.off[:-1], pool.off[1:])])
    np.testing.assert_allclose(full_rz[tok.nonempty], ref[tok.nonempty, 11], atol=1e-5, rtol=0)
    return raw_z, fixed_z, cs


def prefix_values(columns, start, end):
    base, fixed, cs = (value[start:end] for value in columns)
    nonempty = np.isfinite(base)
    corrected_cs = np.where(nonempty, cs, cs[nonempty].mean() if nonempty.any() else 0.)
    return rz_prefix(base, True), rz_prefix(fixed, False), corrected_cs


def synthetic(bench, z, split, source, bundle, manifest, temporary, token_module, table):
    known = A.load_npz(A.HERE / f'{bench}_SYNTHETIC.npz')
    archive = A.load_npz(A.REF / f'RULES_{bench}.npz')
    assert np.array_equal(known['parent'], archive['pseudo_parent'])
    assert np.array_equal(known['kerr'], archive['pseudo_kerr'])
    assert np.array_equal(known['family'], archive['pseudo_family'])
    assert np.array_equal(np.diff(known['off']), archive['pseudo_len'])
    c = Phase.pool_original(bench, z)
    original_layout = A.load_npz(Pos.REPLAY / 'dev_inputs' / 'steps' / f'STEPS_{bench}_C.npz')
    baseline = SimpleNamespace(uids=z['uids'], original_off=original_layout['offsets'],
                               original_nonempty=original_layout['nonempty'])
    original = Pos.dev_tokens(source / 'tokens' / f'TOK_{bench}_C.npz', temporary, baseline, token_module)
    clean_cols = token_columns(original, c, token_module, table)
    clean, changed, parents, corrupt_ids, families, ks = [], [], [], [], [], []
    for family in FAMILIES:
        key = f'{bench}_{family}'
        path = bundle / f'TOK_{key}.npz'
        tok = token_module.Tok(path)
        assert (tok.A, tok.S, tok.T) == manifest[path.name] and tok.info['status'] == 'PASS'
        identity = Pos.read_json(bundle / 'run_identity' / f'run_identity_{key}.json')
        run = Pos.read_json(bundle / 'run_identity' / f'manifest_{key}.json')
        assert run['model_revision'] == 'ef9926d75ab1d54532f6a30dd5e760355eb9aa4d'
        assert run['status'] == 'COMPLETE' and run['n_failed_rows'] == 0
        assert identity['model'] == run['model'] and identity['mode'] == 'instruct' and identity['logprob_top_k'] == 50
        assert len(identity['row_ids']) == tok.A and set(identity['row_ids']) == set(tok.uids)
        assert len(identity['questions_steps']) == tok.A
        v = D.load_pool(A.HERE / 'inputs', bench, family, split)
        assert set(v.side) == {'dev'}
        v, dropped = RA.aligned(v, c)
        assert dropped == 0
        changed_cols = token_columns(tok, v, token_module, table)
        parent_indices = RA.parent_index(v, c)
        for j, (i, k) in enumerate(zip(parent_indices, v.k)):
            if k < 1:
                continue
            parents.append(v.parent[j])
            corrupt_ids.append(v.uids[j])
            families.append(family)
            ks.append(k)
            assert c.off[i] + k < c.off[i + 1] and v.off[j] + k < v.off[j + 1]
            clean.append(prefix_values(clean_cols, c.off[i], c.off[i] + k + 1))
            changed.append(prefix_values(changed_cols, v.off[j], v.off[j] + k + 1))
    n = len(ks)
    assert np.array_equal(parents, known['parent'][:n]) and np.array_equal(families, known['family'][:n])
    assert np.array_equal(ks, known['kerr'][n:]) and known['off'].size == 2 * n + 1
    raw = known['raw'].copy()
    fixed = raw.copy()
    raw[:, 11] = np.concatenate([case[0] for case in clean + changed])
    fixed[:, 11] = np.concatenate([case[1] for case in clean + changed])
    fixed[:, 2] = np.concatenate([case[2] for case in clean + changed])
    assert np.isfinite(raw).all() and np.isfinite(fixed).all()
    known['n_pairs'] = n
    return known, archive, raw, fixed, np.array(corrupt_ids)


def history_parity(bench, z, known, archive, original):
    x1 = L.r0_cols(known['raw'], known['act'], known['off'])
    rg = L.RankGauss(z['raw'], z['act'])
    np.testing.assert_allclose(rg(z['raw'], z['act']), z['head2_input'], atol=1e-12, rtol=0)
    gap = L.gap_flags(x1 @ z['weights1'], known['off'])
    score = rg(known['raw'], known['act']) @ z['weights2']
    assert np.array_equal(gap, archive['pseudo_flags'])
    np.testing.assert_allclose(score, archive['pseudo_sg'], atol=1e-9, rtol=0)
    calibration = A.calibrate(bench, gap, score, known)
    np.testing.assert_allclose(calibration['tau'], original.tau, atol=1e-10, rtol=0)
    assert np.array_equal(z['flags_gap'] & (z['score2'] > calibration['tau']), z['flags_final'])
    return calibration


def center(matrix, pool, tables, transform):
    corrected = matrix.copy()
    for name, j in Pos.COLS.items():
        corrected[:, j] = transform.pos_center_table(matrix[:, j], pool, tables[name])
    return corrected


def matched_calibration(bench, z, raw, p, prefixes, cal):
    rg = L.RankGauss(raw, z['act'])
    x1 = L.r0_cols(raw, z['act'], z['off'])
    (s1, s2), (w1, w2), fits = Phase.fit_maps(x1, rg(raw, z['act']), 'lsml')
    pgap = L.gap_flags(L.r0_cols(prefixes, p['act'], p['off']) @ w1, p['off'])
    ps2 = rg(prefixes, p['act']) @ w2
    gap = L.gap_flags(s1, z['off'])
    selected, rows = cal
    panel = {'evaluation': A.calibrate(bench, pgap[rows], ps2[rows], selected),
             'full_dev': A.calibrate(bench, pgap, ps2, p)}
    output = {name: gap & (s2 > rec['tau']) for name, rec in panel.items()}
    return output, dict(calibration=panel, head1_fit=fits[0], head2_fit=fits[1],
                        w1=w1, w2=w2), gap, pgap, ps2


def predict(source, bundle):
    assert not (HERE / 'FREEZE.json').exists()
    manifest = hashed_manifest(bundle)
    split = Pos.read_json(Pos.REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json')
    ref_path = source / 'frozen/token_level/TABLES.json'
    Pos.check_transfer(ref_path, Pos.TABLE_MD5)
    reference = Pos.read_json(ref_path)
    checked = (Path(__file__), HERE / 'PROTOCOL.md', PARTITION, Path(A.__file__), Path(Pos.__file__),
               source / 'code.zip', ref_path, Pos.REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json')
    files = [*checked, *(p for p in bundle.rglob('*') if p.is_file()), *Pos.SNAPSHOT.rglob('*.py')]
    sources = {str(path): Pos.sha(path) for path in files}
    freeze = {'scope': 'Dev-only paired calibration, no real labels opened', 'sources_sha256': sources,
              'benchmarks': {}, 'command': [sys.executable, '-B', str(Path(__file__)), 'predict', str(source), str(bundle)]}
    with TemporaryDirectory(prefix='recalibrate-position-') as parent:
        temporary = Path(parent)
        token_module, transform = Pos.load_transforms(source / 'code.zip', temporary)
        for bench in Pos.SIZES:
            z = Phase.features(bench)
            original = Pos.replay_baseline(bench, sources)
            c_path = source / 'tokens' / f'TOK_{bench}_C.npz'
            Pos.check_transfer(c_path, Pos.TOKEN_MD5[bench])
            paths = [c_path, A.HERE / f'{bench}_SYNTHETIC.npz']
            for family in FAMILIES:
                paths += [A.HERE / 'inputs' / 'steps' / f'STEPS_{bench}_{family}.npz',
                          A.HERE / 'inputs' / 'inputs' / f'SIDECAR_{bench}_{family}.jsonl']
            sources.update({str(path): Pos.sha(path) for path in paths})
            dev_arms, tables = Pos.fit_corrections(bench, original, c_path, temporary, token_module, transform, reference)
            known, archive, repaired, corrected, child = synthetic(
                bench, z, split, source, bundle, manifest, temporary, token_module, tables['token_position'])
            legacy = history_parity(bench, z, known, archive, original)
            fold, _ = Phase.partition(z, bench)
            by_uid = dict(zip(z['uids'], fold))
            pair_fold = np.array([by_uid[uid] for uid in known['parent'][:known['n_pairs']]])
            cal_ids = np.flatnonzero(pair_fold == 'calibration')
            assert len(cal_ids) and (fold == 'evaluation').any()
            assert set(known['family'][cal_ids]) == set(FAMILIES)
            cal = Phase.slice_pairs(known, cal_ids)
            pp = SimpleNamespace(off=known['off'], pos=np.arange(known['off'][-1]) -
                                 np.repeat(known['off'][:-1], np.diff(known['off'])))
            prefix_arms = dict(original_recalibrated=repaired, step_position=repaired,
                               step_and_token_position=corrected)
            arrays = dict(uids=z['uids'], off=z['off'], evaluation=fold == 'evaluation',
                          pair_fold=pair_fold, pseudo_off=known['off'], pseudo_kerr=known['kerr'],
                          pseudo_family=known['family'], pseudo_parent=known['parent'], child_uids=child)
            arms = {ARMS[0]: dict(calibration={p: legacy for p in PANELS})}
            for panel in PANELS:
                arrays[f'{ARMS[0]}_{panel}'] = z['flags_final']
            for arm in ARMS[1:]:
                rr = dev_arms.get(arm, z['raw'])
                pr = prefix_arms[arm]
                if arm in dev_arms:
                    tab = tables['step_position'][arm]
                    rr = center(rr, original.pool, tab, transform)
                    pr = center(pr, pp, tab, transform)
                flags, arms[arm], _, pgap, ps2 = matched_calibration(bench, z, rr, known, pr, cal)
                for panel, values in flags.items():
                    arrays[f'{arm}_{panel}'] = values
                arrays[f'{arm}_pseudo_gap'] = pgap
                arrays[f'{arm}_pseudo_global'] = ps2
            path = HERE / f'{bench}_PREDICTIONS.npz'
            with path.open('xb') as handle:
                np.savez_compressed(handle, **arrays)
            freeze['benchmarks'][bench] = dict(parity='PASS', n_pairs=known['n_pairs'],
                pairs_by_family={f: int(np.count_nonzero(known['family'][:known['n_pairs']] == f)) for f in FAMILIES},
                calibration_pairs=len(cal_ids), calibration_pairs_by_family={f: int(np.count_nonzero(known['family'][cal_ids] == f)) for f in FAMILIES},
                predictions_sha256=Pos.sha(path), tables=tables, arms=arms)
            print(bench, 'legacy parity PASS', 'paired prefixes', known['n_pairs'], 'heldout calibration pairs', len(cal_ids), flush=True)
    assert all(Pos.sha(Path(path)) == checksum for path, checksum in sources.items())
    Pos.save_json(HERE / 'FREEZE.json', Phase.clean(freeze))


def evaluate_panel(bench, panel, predictions, labels, bench_meta):
    head = predictions['evaluation'] if panel == 'evaluation' else np.ones(len(labels['uids']), bool)
    flat = np.repeat(head, np.diff(labels['off']))
    off = np.r_[0, np.cumsum(np.diff(labels['off'])[head])]
    data = SimpleNamespace(bench=bench, off=off, lab=labels['lab'][head], sub=labels['sub'][head],
                           err=labels['err'][flat], keep=labels['keep'][flat])
    boot = Pos.Boot(labels['group'][head], draws=2000, seed=20261118)
    metric = 'F1' if bench == 'processbench' else 'PRMScore'
    scores, preds, arms = {}, {}, {}
    for name in ARMS:
        flags = predictions[f'{name}_{panel}'][flat]
        preds[name] = L.pb_predict(flags, off)
        scores[name] = RA.score_flags(data, flags, boot.W, boot.gi, preds[name])
        arms[name] = RA.strip(scores[name])
        if bench == 'processbench':
            arms[name]['exact'] = int(np.count_nonzero((data.lab >= 0) & (preds[name] == data.lab)))
            arms[name]['clean'] = int(np.count_nonzero((data.lab < 0) & (preds[name] < 0)))
        cal = bench_meta['arms'][name]['calibration'][panel]
        arms[name].update({key: cal[key] for key in ('tau', 'beta', 'synthetic_metric')})
    comparisons = [('original_recalibrated', 'syncal_frozen'), ('step_position', 'original_recalibrated'),
                   ('step_and_token_position', 'original_recalibrated'), ('step_and_token_position', 'step_position')]
    deltas = {f'{name}_vs_{ref}': RA.diff_ci(scores[name], scores[ref], metric) for name, ref in comparisons}
    return dict(metric=metric, n_checked=int(head.sum()), n_total=int(head.sum()), n_groups=len(boot.u),
                n_official_steps=int(data.keep.sum()), n_errors=int((data.lab >= 0).sum()), arms=arms, deltas=deltas)


def evaluate():
    seal = HERE / 'FREEZE.json'
    freeze = Pos.read_json(seal)
    assert freeze['sources_sha256'][str(Path(__file__))] == Pos.sha(Path(__file__))
    result = dict(scope='Matched dev evaluation; no official test scores opened', freeze_sha256=Pos.sha(seal), benchmarks={})
    for bench, meta in freeze['benchmarks'].items():
        pred = HERE / f'{bench}_PREDICTIONS.npz'
        dev = Pos.REPLAY / f'{bench}_dev.npz'
        assert Pos.sha(pred) == meta['predictions_sha256']
        assert Pos.sha(dev) == freeze['sources_sha256'][str(dev)]
        with np.load(pred, allow_pickle=False) as p, np.load(dev, allow_pickle=False) as z:
            assert np.array_equal(p['uids'], z['uids']) and np.array_equal(p['off'], z['off'])
            result['benchmarks'][bench] = {name: evaluate_panel(bench, name, p, z, meta) for name in PANELS}
        for panel, rec in result['benchmarks'][bench].items():
            print(bench, panel, rec['n_checked'], {arm: round(values[rec['metric']], 4) for arm, values in rec['arms'].items()})
    Pos.save_json(HERE / 'RESULT.json', Phase.clean(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    predict_args = sub.add_parser('predict')
    predict_args.add_argument('source', type=Path)
    predict_args.add_argument('bundle', type=Path)
    sub.add_parser('evaluate')
    args = parser.parse_args()
    if args.command == 'predict':
        predict(args.source.resolve(), args.bundle.resolve())
    else:
        evaluate()

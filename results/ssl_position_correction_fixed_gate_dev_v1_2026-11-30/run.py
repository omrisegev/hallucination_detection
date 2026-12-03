"""Fit and freeze position-corrected dev predictions, then evaluate them separately."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import scipy

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
REPLAY = RESULTS / 'ssl_feature_diagnostics_v1_2026-11-26' / 'replay'
SNAPSHOT = REPLAY / 'snapshot'
SYNCAL = RESULTS / 'ssl_step_threshold_v1'
SOURCE = 'results/realized_z_stability_v1'
ZIP_SHA256 = '75b1a7af0eda2b7e7682c30987f392ec6acddecf8743ae0d321536fce8812e2f'
SIZES = {'processbench': (1695, 12703), 'prmbench': (3499, 47593)}
TOKEN_MD5 = {
    'processbench': 'f98892b8284b760812c68c776e9af577',
    'prmbench': 'ab0c8fcd5ee7eeab025db980d7915533',
}
TABLE_MD5 = '82005aae5d45d886774717b5c6a9cc54'
COLS = {'chosen_surprisal': 2, 'realized_z': 11, 'realized_drv': 12}
ARMS = ('syncal', 'step_position', 'step_and_token_position')

os.environ['HD_ROOT'] = str(SNAPSHOT)
sys.path.insert(0, str(SNAPSHOT / 'results/ssl_one_experiment_v1'))
import ssl_lib as L
import ssl_data as D
from ssl_stages import Boot
from run_analysis import diff_ci, score_flags


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def check_transfer(path, expected):
    # The source manifest publishes MD5 for transfer parity; record SHA-256 for the replay.
    with path.open('rb') as handle:
        actual = hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
    assert actual == expected, f'{path.name}: source manifest checksum mismatch'


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def load_transforms(archive, temporary):
    assert sha(archive) == ZIP_SHA256, 'The a424b15d code bundle hash changed'
    paths = ('token_level/tl_lib.py', 'agent_feature_fix/transforms.py',
             'agent_feature_fix/common.py', 'readout_calib/calib.py',
             'readout_calib/calib_within.py')
    with ZipFile(archive) as bundle:
        for path in paths:
            target = temporary / SOURCE / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(f'{SOURCE}/{path}'))
    original_path = sys.path.copy()
    sys.path[:0] = [str(temporary / SOURCE / part) for part in ('token_level', 'agent_feature_fix')]
    try:
        token = importlib.import_module('tl_lib')
        step = importlib.import_module('transforms')
    finally:
        sys.path[:] = original_path
    assert step.L is L and step.SD is D, 'Transform loaded a different SynCal implementation'
    assert Path(token.__file__).is_relative_to(temporary)
    return token, step


def counts(flags, off):
    return np.add.reduceat(flags.astype(int), off[:-1])


def fixed_budget_flags(score, eligible, budget, off):
    # GAP ranks its answer-z of the within-answer score, including stable tie breaking.
    assert np.isfinite(score).all() and np.all(counts(eligible, off) >= budget)
    ranked = np.where(eligible, L.answer_z(score, off), -np.inf)
    flags = L.topk_flags(ranked, off, budget)
    assert np.array_equal(counts(flags, off), budget)
    assert not (flags & ~eligible).any()
    return flags


def replay_baseline(bench, sources):
    dev = REPLAY / f'{bench}_dev.npz'
    steps = REPLAY / 'dev_inputs' / 'steps' / f'STEPS_{bench}_C.npz'
    split = REPLAY / 'dev_inputs' / 'inputs' / 'SPLIT.json'
    ref_flags = SYNCAL / 'dev_rule_agentS2' / 'out' / f'RULES_{bench}.npz'
    info = SYNCAL / 'out' / ('PHASE1_INFO.json' if bench == 'processbench' else 'PRMB_PHASE1_INFO.json')
    manifest = REPLAY / 'MANIFEST.json'
    checksums = {str(path): sha(path) for path in (dev, steps, split, ref_flags, info, manifest)}
    assert checksums[str(dev)] == read_json(manifest)['exports'][dev.name]['sha256']
    sources.update(checksums)
    tau = read_json(info)['tau']
    with np.load(dev, allow_pickle=False) as stored, np.load(steps, allow_pickle=False) as z:
        assert json.loads(str(z['info']))['gate']['status'] == 'PASS'
        uids = z['uids'].astype(str)
        split_meta = read_json(split)[bench]
        assert set(uids) == set(split_meta) and all(s[1] == 'dev' for s in split_meta.values())
        assert np.array_equal(uids, stored['uids'])
        original_off = z['offsets']
        assert np.all(np.diff(original_off) > 0)
        nonempty = z['nonempty'].astype(bool)
        keep = nonempty if bench == 'processbench' else np.ones_like(nonempty)
        off = np.r_[0, np.cumsum(counts(keep, original_off))]
        assert (len(uids), int(off[-1])) == SIZES[bench] and np.all(np.diff(off) > 0)
        assert np.array_equal(off, stored['off'])
        pool = SimpleNamespace(bench=bench, off=off, nonempty=nonempty[keep],
                               hard=z['stats'][keep].astype(float), step5=z['step5'][keep].astype(float),
                               act=z['digit_active'][keep].astype(bool),
                               pos=np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off)))
        raw = D.readout(pool)
        assert np.array_equal(raw, stored['raw']) and np.array_equal(pool.act, stored['act'])
        score1, weights1, meta = L.lsml_linear(L.r0_cols(raw, pool.act, off))
        score2, _, _ = L.lsml_linear(L.RankGauss(raw, pool.act)(raw, pool.act))
        if np.corrcoef(score2, score1)[0, 1] < 0:
            score2 = -score2
        np.testing.assert_allclose(score1, stored['score1'], atol=1e-9, rtol=0)
        np.testing.assert_allclose(score2, stored['score2'], atol=1e-9, rtol=0)
        gap = L.gap_flags(score1, off)
        eligible = score2 > tau
        final = gap & eligible
        assert np.array_equal(eligible, stored['score2'] > tau)
        assert np.array_equal(gap, stored['flags_gap']) and np.array_equal(final, stored['flags_final'])
    with np.load(ref_flags, allow_pickle=False) as frozen:
        assert np.array_equal(uids, frozen['uids'].astype(str))
        assert np.array_equal(final, frozen['flagsC'])
    budget = counts(final, off)
    assert np.array_equal(fixed_budget_flags(score1, eligible, budget, off), final)
    return SimpleNamespace(pool=pool, uids=uids, original_off=original_off, original_nonempty=nonempty,
                           keep=keep, raw=raw, score1=score1, score2=score2, weights=weights1,
                           tau=tau, eligible=eligible, budget=budget, gap=gap, flags=final, fit=meta)


def dev_tokens(path, temporary, baseline, token_module):
    """Slice out dev answers before running token transforms or estimating a table."""
    with np.load(path, allow_pickle=False) as full:
        uids = full['uids'].astype(str)
        answer_mask = np.isin(uids, baseline.uids)
        assert len(set(uids)) == len(uids) and np.array_equal(uids[answer_mask], baseline.uids)
        step_off, tok_off = (full[key] for key in ('step_off', 'tok_off'))
        step_lengths, token_lengths = np.diff(step_off), np.diff(tok_off)
        step_mask = np.repeat(answer_mask, step_lengths)
        tok_mask = np.repeat(answer_mask, token_lengths)
        data = dict(uids=uids[answer_mask], info=full['info'],
                    step_off=np.r_[0, np.cumsum(step_lengths[answer_mask])],
                    tok_off=np.r_[0, np.cumsum(token_lengths[answer_mask])])
        for key in ('nonempty', 'span', 'rz_base', 'rd_base', 'cs_base'):
            data[key] = full[key][step_mask]
        for key in ('cs', 'ex', 've', 'cens', 'tid', 'pa', 'ps'):
            data[key] = full[key][tok_mask]
    assert np.array_equal(data['step_off'], baseline.original_off)
    assert np.array_equal(data['nonempty'], baseline.original_nonempty)
    dev_path = temporary / f'dev-{path.name}'
    np.savez(dev_path, **data)
    return token_module.Tok(dev_path)


def fit_corrections(bench, baseline, path, temporary, token_module, step_module, reference):
    token = dev_tokens(path, temporary, baseline, token_module)
    keep, raw, pool = baseline.keep, baseline.raw, baseline.pool
    for key, column in (('cs_base', 2), ('rz_base', 11), ('rd_base', 12)):
        np.testing.assert_allclose(getattr(token, key)[keep], raw[:, column], atol=1e-6, rtol=0)
    position_cell = token_module.cells(token)
    fit_mask = token.step_of_tok >= 0
    cs_table = token_module.fit_table(token.cs, position_cell, fit_mask)
    ex_table = token_module.fit_table(token.ex, position_cell, fit_mask)
    token_counts = np.bincount(position_cell[fit_mask], minlength=len(cs_table))
    ref_token = reference[f'{bench}/dev/token_null']
    np.testing.assert_array_equal(token_counts, ref_token['n_tokens'])
    np.testing.assert_allclose(cs_table, ref_token['cs'], atol=1e-10, rtol=0)
    np.testing.assert_allclose(ex_table, ref_token['excess'], atol=1e-10, rtol=0)
    token_fixed = raw.copy()
    token_fixed[:, 2] = token_module.step_top(token, token.cs - cs_table[position_cell])[keep]
    token_fixed[:, 11] = token_module.step_rz(
        token, token.ex - ex_table[position_cell], despike=False)[keep]
    matrices = dict(zip(ARMS[1:], (raw, token_fixed)))
    table = dict(n_fit_answers=len(token.uids), token_count=int(fit_mask.sum()),
                 token_position=dict(chosen_surprisal=cs_table.tolist(), excess=ex_table.tolist(),
                                     n_tokens_by_cell=token_counts.tolist()), step_position={})
    for arm, values in matrices.items():
        table['step_position'][arm] = {name: step_module.pos_table(values[:, j], pool) for name, j in COLS.items()}
    ref_step = reference[f'{bench}/dev/T1_pos_median']
    for name, short in zip(COLS, ('cs', 'rz', 'rd')):
        actual = table['step_position']['step_position'][name]
        expected = {int(k): v for k, v in ref_step[short].items()}
        assert actual.keys() == expected.keys()
        np.testing.assert_allclose(list(actual.values()), [expected[k] for k in actual], atol=1e-10, rtol=0)
    return matrices, table


def predict(bundle_dir):
    assert not any((OUT / name).exists() for name in ('FREEZE.json', 'TABLES.json', 'RESULT.json'))
    code = bundle_dir / 'code.zip'
    reference_path = bundle_dir / 'frozen/token_level/TABLES.json'
    check_transfer(reference_path, TABLE_MD5)
    reference = read_json(reference_path)
    sources = {str(p): sha(p) for p in (code, reference_path, Path(__file__), OUT / 'PROTOCOL.md')}
    snapshot_sources = [*SNAPSHOT.rglob('*.py')]
    sources.update({str(path): sha(path) for path in sorted(snapshot_sources)})
    with TemporaryDirectory(prefix='syncal-position-') as folder:
        temporary = Path(folder)
        token_module, step_module = load_transforms(code, temporary)
        baselines, matrices = {}, {}
        tables = {'source_side': 'dev', 'token_cell_definition': reference['cell_def'], 'benchmarks': {}}
        for bench in SIZES:
            baselines[bench] = replay_baseline(bench, sources)
            print(f'{bench}: exact SynCal replay and budget parity', flush=True)
            token_path = bundle_dir / 'tokens' / f'TOK_{bench}_C.npz'
            check_transfer(token_path, TOKEN_MD5[bench])
            sources[str(token_path)] = sha(token_path)
            matrices[bench], tables['benchmarks'][bench] = fit_corrections(
                bench, baselines[bench], token_path, temporary, token_module, step_module, reference)
        table_path = OUT / 'TABLES.json'
        save_json(table_path, tables)
        frozen_tables = read_json(table_path)
        freeze = dict(source_side='dev', labels_accessed=False, sources_sha256=sources,
                      tables_sha256=sha(table_path), benchmarks={},
                      runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__),
                      command=[sys.executable, '-B', str(Path(__file__)), 'predict', str(bundle_dir)])
        for bench, baseline in baselines.items():
            pool = baseline.pool
            arrays = dict(uids=baseline.uids, offsets=pool.off, eligibility=baseline.eligible,
                          budget=baseline.budget, global_score=baseline.score2, syncal=baseline.flags,
                          syncal_gap=baseline.gap, syncal_score=baseline.score1, syncal_weights=baseline.weights)
            fits = {'syncal': baseline.fit}
            for arm, values in matrices[bench].items():
                corrected = values.copy()
                step_tables = frozen_tables['benchmarks'][bench]['step_position'][arm]
                for name, j in COLS.items():
                    medians = {int(k): v for k, v in step_tables[name].items()}
                    corrected[:, j] = step_module.pos_center_table(values[:, j], pool, medians)
                score, weights, fits[arm] = L.lsml_linear(L.r0_cols(corrected, pool.act, pool.off))
                arrays[arm] = fixed_budget_flags(score, baseline.eligible, baseline.budget, pool.off)
                arrays[f'{arm}_gap'] = L.gap_flags(score, pool.off)
                arrays[f'{arm}_score'] = score
                arrays[f'{arm}_weights'] = weights
            path = OUT / f'{bench}_FROZEN_FLAGS.npz'
            with path.open('xb') as handle:
                np.savez_compressed(handle, **arrays)
            freeze['benchmarks'][bench] = dict(flags_file=path.name, flags_sha256=sha(path),
                                               n_answers=len(baseline.uids), n_steps=int(pool.off[-1]),
                                               tau=baseline.tau, head1_fits=fits)
            print(f'{bench}: all three arms frozen', flush=True)
        save_json(OUT / 'FREEZE.json', freeze)


def outcomes(pred, onset, known_error):
    return dict(exact=int(np.sum(known_error & (pred == onset))),
                early=int(np.sum(known_error & (0 <= pred) & (pred < onset))),
                late=int(np.sum(known_error & (pred > onset))),
                no_flag=int(np.sum(known_error & (pred < 0))))


def compare(ref, arm, predictions, scores, uids, known_error, onset, metric, data, flags):
    old, new = predictions[ref], predictions[arm]
    old_hit, new_hit = known_error & (old == onset), known_error & (new == onset)
    rescued, lost = new_hit & ~old_hit, old_hit & ~new_hit
    assert int(new_hit.sum()) - int(old_hit.sum()) == int(rescued.sum()) - int(lost.sum())
    result = dict(rescued=int(rescued.sum()), lost=int(lost.sum()),
                  net=int(rescued.sum() - lost.sum()), first_prediction_changed=int(np.sum(old != new)),
                  metric_change=diff_ci(scores[arm], scores[ref], metric),
                  rescue_cases=[dict(uid=uids[i], gold=int(onset[i]), before=int(old[i]), after=int(new[i]))
                                for i in np.flatnonzero(rescued)],
                  loss_cases=[dict(uid=uids[i], gold=int(onset[i]), before=int(old[i]), after=int(new[i]))
                              for i in np.flatnonzero(lost)])
    if data.bench == 'prmbench':
        errors = data.err & data.keep
        result['error_steps_rescued'] = int(np.sum(errors & ~flags[ref] & flags[arm]))
        result['error_steps_lost'] = int(np.sum(errors & flags[ref] & ~flags[arm]))
    return result


def evaluate_benchmark(bench, dev, stored, parity):
    off, uids, groups, onset = (dev[key] for key in ('off', 'uids', 'group', 'lab'))
    error_answers = onset >= 0
    if bench == 'prmbench':
        error_answers &= dev['keep'][off[:-1]]
    data = SimpleNamespace(bench=bench, off=off, lab=onset, sub=dev['sub'], err=dev['err'], keep=dev['keep'])
    boot = Boot(groups, draws=2000, seed=20261118)
    assert np.array_equal(uids, stored['uids']) and np.array_equal(off, stored['offsets'])
    preds, scores, flags, arms = {}, {}, {}, {}
    for arm in ARMS:
        flags[arm] = stored[arm]
        assert np.array_equal(counts(flags[arm], off), stored['budget'])
        assert not (flags[arm] & ~stored['eligibility']).any()
        preds[arm] = L.pb_predict(flags[arm], off)
        assert np.array_equal(preds[arm] >= 0, stored['budget'] > 0)
        scores[arm] = score_flags(data, flags[arm], boot.W, boot.gi, preds[arm])
        gold_rows = off[:-1][error_answers] + onset[error_answers]
        arms[arm] = dict(**outcomes(preds[arm], onset, error_answers),
                         gap_includes_onset=int(stored[f'{arm}_gap'][gold_rows].sum()),
                         fixed_flags_include_onset=int(flags[arm][gold_rows].sum()),
                         metrics={key: val for key, val in scores[arm].items() if key != '_boot'})
    metric = parity['metric_key']
    assert abs(scores['syncal'][metric] - parity['final_metric']) < 1e-10
    pairs = [('syncal', arm) for arm in ARMS[1:]] + [('step_position', 'step_and_token_position')]
    comparisons = {f'{arm}_vs_{ref}': compare(ref, arm, preds, scores, uids, error_answers,
                                              onset, metric, data, flags) for ref, arm in pairs}
    result = dict(n_checked=len(uids), n_total=SIZES[bench][0], coverage_flag='', n_groups=len(boot.u),
                  n_steps=int(off[-1]), n_official_steps=int(data.keep.sum()),
                  n_annotated_error_answers=int(error_answers.sum()),
                  n_open_answers=int((stored['budget'] > 0).sum()), n_final_flags=int(stored['budget'].sum()),
                  metric=metric, baseline_parity=True, identical_gate_and_budget=True,
                  all_final_flags_above_frozen_tau=True, arms=arms, comparisons=comparisons)
    if bench == 'processbench':
        result['n_clean_answers'] = int((~error_answers).sum())
        result['correct_clean_answers_all_arms'] = int(np.sum(~error_answers & (stored['budget'] == 0)))
    return result


def evaluate():
    freeze_path = OUT / 'FREEZE.json'
    freeze = read_json(freeze_path)
    assert freeze['labels_accessed'] is False and freeze['tables_sha256'] == sha(OUT / 'TABLES.json')
    assert freeze['sources_sha256'][str(Path(__file__))] == sha(Path(__file__))
    result = dict(scope='Full dev only; fit and evaluation use the same answer pool',
                  freeze_sha256=sha(freeze_path), benchmarks={},
                  command=[sys.executable, '-B', str(Path(__file__)), 'evaluate'])
    parity = read_json(REPLAY / 'PARITY.json')['benchmarks']
    for bench, meta in freeze['benchmarks'].items():
        dev_path = REPLAY / f'{bench}_dev.npz'
        predictions_path = OUT / meta['flags_file']
        assert sha(dev_path) == freeze['sources_sha256'][str(dev_path)]
        assert sha(predictions_path) == meta['flags_sha256']
        with np.load(dev_path, allow_pickle=False) as dev, np.load(predictions_path, allow_pickle=False) as stored:
            result['benchmarks'][bench] = evaluate_benchmark(bench, dev, stored, parity[bench])
    save_json(OUT / 'RESULT.json', result)
    for bench, values in result['benchmarks'].items():
        print(bench, {name: (arm['exact'], arm['metrics'][values['metric']]) for name, arm in values['arms'].items()})
        print({name: (delta['rescued'], delta['lost'], delta['metric_change'])
               for name, delta in values['comparisons'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('predict').add_argument('bundle_dir', type=Path)
    commands.add_parser('evaluate')
    args = parser.parse_args()
    if args.command == 'predict':
        predict(args.bundle_dir.resolve())
    else:
        evaluate()

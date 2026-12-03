"""Evaluate the locked positive-jump fallback on the original PB test side.

These question groups are disjoint from the dev groups that informed the rule.
The test side was used previously for SynCal and descriptive diagnostics.
Run predict, then evaluate with the same --out. No test labels enter prediction.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter


OUT = Path(__file__).resolve().parent
RESULTS = OUT.parent
DIAGNOSTICS = RESULTS / 'ssl_feature_diagnostics_v1_2026-11-26'
TEST = RESULTS / 'ssl_step_threshold_v1' / 'out'
TEST_SCORES = TEST / 'PHASE1_TEST_FLAGS.npz'
SPLIT = DIAGNOSTICS / 'inputs' / 'metadata' / 'SPLIT.json'
STEPS = DIAGNOSTICS / 'inputs' / 'steps' / 'STEPS_processbench_C.npz'
PB_SOURCE = RESULTS / 'prm_boost_processbench_v1'
TEXT = PB_SOURCE / 'inputs' / 'answers.json'
GOLD = PB_SOURCE / 'local' / 'processbench_gold.json'
DEV_PARENT = RESULTS / 'ssl_pb_change_point_anchor_dev_v1_2026-11-30'
DEV_AUDIT = RESULTS / 'ssl_pb_change_point_fallback_audit_2026-11-30'
DEV_EMA = RESULTS / 'ssl_pb_ema_first_crossing_dev_v1_2026-11-28'
DEV_INFO = json.loads((DEV_EMA / 'FREEZE.json').read_text())

# Use the exact change-point function and archived scorer from the development run.
spec = importlib.util.spec_from_file_location('dev_change_point', DEV_PARENT / 'run.py')
dev_change_point = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev_change_point)
L = dev_change_point.L
ARMS = ('syncal', 'change_point_alone', 'change_point_anchor_ema', 'positive_jump_fallback')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')
    print(path.read_text())


def predict_masks(offsets, within, global_risk, gap, baseline):
    tau, alpha = DEV_INFO['syn_cal_tau'], DEV_INFO['alpha']
    above = global_risk > tau
    assert np.array_equal(gap, L.gap_flags(within, offsets))
    assert np.array_equal(baseline, gap & above)
    original = L.pb_predict(baseline, offsets)
    masks = {name: baseline.copy() for name in ARMS}
    anchors = np.full(len(original), -1)
    for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        incumbent = original[i]
        if incumbent < 0:
            continue
        section = slice(start, stop)
        scores = within[section]
        cp = anchors[i] = dev_change_point.change_point(global_risk[section])
        direct = cp if cp < incumbent and above[start + cp] else incumbent
        ema, _ = lfilter([alpha], [1, alpha - 1], scores, zi=[(1 - alpha) * scores[0]])
        jumps = np.r_[0.0, scores[1:] - ema[:-1]]
        candidates = np.arange(max(1, cp - 1), min(incumbent, cp + 3))
        eligible = candidates[
            ~gap[start + candidates] & above[start + candidates]
            & (jumps[candidates] > max(0.0, jumps[incumbent]))
        ]
        hybrid = eligible[0] if eligible.size else incumbent
        fallback = hybrid
        if hybrid == incumbent and direct < incumbent and jumps[direct] > 0:
            fallback = direct
        for name, replacement in zip(ARMS[1:], (direct, hybrid, fallback)):
            if replacement != incumbent:
                assert replacement < incumbent and not gap[start + replacement] and above[start + replacement]
                masks[name][start + incumbent] = False
                masks[name][start + replacement] = True
    budgets = np.add.reduceat(baseline.astype(int), offsets[:-1])
    for name, mask in masks.items():
        assert np.array_equal(np.add.reduceat(mask.astype(int), offsets[:-1]), budgets), name
        assert np.array_equal(L.pb_predict(mask, offsets) >= 0, original >= 0), name
    return masks, anchors


def replay_dev():
    source = Path(DEV_INFO['source'])
    frozen = DEV_PARENT / 'FROZEN_FLAGS.npz'
    seal = json.loads((DEV_PARENT / 'FREEZE.json').read_text())
    audit = json.loads((DEV_AUDIT / 'RESULT.json').read_text())
    assert sha(source) == DEV_INFO['source_sha256'] == seal['source_sha256'] == audit['source_sha256']
    assert sha(frozen) == seal['flags_sha256'] == audit['parent_flags_sha256']
    assert sha(DEV_PARENT / 'run.py') == seal['script_sha256']
    with np.load(source, allow_pickle=False) as data, np.load(frozen, allow_pickle=False) as cached:
        uids, groups, offsets = (data[key] for key in ('uids', 'group', 'off'))
        assert np.array_equal(uids, cached['uids']) and np.array_equal(offsets, cached['offsets'])
        scores = [data[key] for key in ('score1', 'score2', 'flags_gap', 'flags_final')]
        masks, anchors = predict_masks(offsets, *scores)
        assert np.array_equal(anchors, cached['anchors'])
        for name in ARMS[:-1]:
            assert np.array_equal(masks[name], cached[name]), name
    baseline = L.pb_predict(masks['syncal'], offsets)
    expected = L.pb_predict(masks['change_point_anchor_ema'], offsets)
    uid_index = {uid: i for i, uid in enumerate(uids)}
    for case in audit['cases']:
        if case['accepted']:
            i = uid_index[case['uid']]
            assert expected[i] == baseline[i] == case['original']
            expected[i] = case['change_point']
    assert np.array_equal(L.pb_predict(masks['positive_jump_fallback'], offsets), expected)
    return uids, groups


def predict(out):
    dev_uids, dev_groups = replay_dev()
    info = json.loads((TEST / 'PHASE1_INFO.json').read_text())
    download = json.loads((DIAGNOSTICS / 'inputs' / 'DOWNLOAD_MANIFEST.json').read_text())
    input_meta = {Path(row['local']).name: row['sha256'] for row in download['files']}
    source_meta = json.loads((TEXT.parent / 'INPUT_MANIFEST.json').read_text())['sha256']
    assert sha(TEST_SCORES) == info['phase1_npz_sha256']
    for file, expected in ((SPLIT, input_meta[SPLIT.name]), (STEPS, input_meta[STEPS.name]), (TEXT, source_meta[TEXT.name])):
        assert sha(file) == expected, file
    assert info['tau'] == DEV_INFO['syn_cal_tau']
    full_split = json.loads(SPLIT.read_text())['processbench']
    with np.load(TEST_SCORES, allow_pickle=False) as saved, np.load(STEPS, allow_pickle=False) as steps:
        uids = saved['uids']
        full_uids, raw_offsets, nonempty = (steps[key] for key in ('uids', 'offsets', 'nonempty'))
        assert len(uids) == len(set(uids)) == info['n_test_answers']
        assert set(full_uids) == set(full_split) and np.all(np.diff(raw_offsets) > 0)
        test = np.array([full_split[uid][1] == 'test' for uid in full_uids])
        assert np.array_equal(uids, full_uids[test]) and np.array_equal(dev_uids, full_uids[~test])
        assert nonempty.all()
        offsets = np.r_[0, np.cumsum(np.diff(raw_offsets)[test])]
        assert offsets[-1] == info['n_test_steps']
        scores = [saved[key] for key in ('s0T', 'sgT', 'f0', 'flagsC')]
        assert all(score.shape == (offsets[-1],) and np.isfinite(score).all() for score in scores)
    test_groups = np.array([full_split[uid][0] for uid in uids])
    assert all(full_split[uid] == [group, 'dev'] for uid, group in zip(dev_uids, dev_groups))
    assert not set(dev_uids).intersection(uids)
    assert len(set(test_groups)) == info['n_test_groups'] and not set(dev_groups).intersection(test_groups)
    questions = {row['uid']: ' '.join(row['question'].split()) for row in json.loads(TEXT.read_text())}
    assert set(questions) == set(full_uids)
    assert not {questions[uid] for uid in dev_uids}.intersection(questions[uid] for uid in uids)

    masks, anchors = predict_masks(offsets, *scores)
    path = out / 'FROZEN_FLAGS.npz'
    with path.open('xb') as file:
        np.savez_compressed(file, uids=uids, offsets=offsets, group=test_groups, anchors=anchors, **masks)
    write_json(out / 'FREEZE.json', {
        'scope': 'PB original test side; used previously for other analyses; disjoint from rule development',
        'test_answers': len(uids), 'test_question_groups': len(set(test_groups)), 'test_steps': int(offsets[-1]),
        'dev_answers': len(dev_uids), 'dev_question_groups': len(set(dev_groups)),
        'overlap': {'answer_uids': 0, 'question_groups': 0, 'whitespace_normalized_question_text': 0},
        'exact_dev_replay': True, 'test_labels_read': False, 'per_answer_budgets_and_gate': 'identical',
        'rules': {'alpha': DEV_INFO['alpha'], 'tau': info['tau'], 'window': [-1, 2], 'fallback_jump_cutoff': 0},
        'test_scores_sha256': sha(TEST_SCORES), 'flags_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
        'predict_command': [sys.executable, '-B', str(Path(__file__)), 'predict', '--out', str(out)],
    })


def evaluate(out):
    from run_analysis import pb_boot
    from ssl_stages import Boot

    freeze = json.loads((out / 'FREEZE.json').read_text())
    path = out / 'FROZEN_FLAGS.npz'
    assert sha(path) == freeze['flags_sha256'] and sha(Path(__file__)) == freeze['script_sha256']
    manifest = json.loads((TEXT.parent / 'INPUT_MANIFEST.json').read_text())
    assert sha(GOLD) == manifest['sha256'][GOLD.name]
    gold = {row['uid']: row for row in json.loads(GOLD.read_text())}
    with np.load(path, allow_pickle=False) as masks:
        uids, offsets, groups = (masks[key] for key in ('uids', 'offsets', 'group'))
        rows = [gold[uid] for uid in uids]
        labels = np.array([row['label'] for row in rows])
        subsets = np.array([row['subset'] for row in rows])
        lengths = np.diff(offsets)
        assert np.array_equal(lengths, [row['n_steps'] for row in rows])
        assert np.all((labels >= -1) & (labels < lengths))
        predictions = {name: L.pb_predict(masks[name], offsets) for name in ARMS}
    boot = Boot(groups, draws=2000, seed=20261118)
    pool = SimpleNamespace(lab=labels, sub=subsets)
    error = labels >= 0
    hits = {name: error & (prediction == labels) for name, prediction in predictions.items()}
    draws = {name: pb_boot(pool, p, boot.W, boot.gi)['F1'] for name, p in predictions.items()}
    arms = {}
    for name in ARMS:
        pred = predictions[name]
        metrics = L.pb_metrics(pred, labels, subsets)
        assert np.isclose(metrics['average F1'], draws[name][0], rtol=0, atol=1e-10)
        arms[name] = dict(exact=int(hits[name].sum()), f1=metrics['average F1'],
                          clean_correct=int((~error & (pred < 0)).sum()))
    historical = json.loads((TEST / 'PHASE2_TEST_RESULT.json').read_text())
    assert abs(arms['syncal']['f1'] - historical['full']['C']['F1']) < 0.0001
    candidate, reference = 'positive_jump_fallback', 'change_point_alone'
    delta = draws[candidate] - draws[reference]
    rescues = hits[candidate] & ~hits[reference]
    losses = hits[reference] & ~hits[candidate]
    changed = predictions[candidate] != predictions[reference]
    write_json(out / 'RESULT.json', {
        'scope': freeze['scope'], 'n_checked': len(labels), 'n_population': freeze['test_answers'], 'coverage_flag': '',
        'question_groups': len(boot.u), 'error_answers': int(error.sum()), 'clean_answers': int((~error).sum()),
        'arms': arms, 'fallback_vs_change_point_alone': {
            'changed': int(changed.sum()), 'rescued': int(rescues.sum()), 'lost': int(losses.sum()),
            'delta_f1': float(delta[0]), 'ci95': L.ci(delta),
            'rescued_uids': uids[rescues].tolist(), 'lost_uids': uids[losses].tolist(),
        },
        'gold_sha256': sha(GOLD), 'freeze': freeze,
        'evaluate_command': [sys.executable, '-B', str(Path(__file__)), 'evaluate', '--out', str(out)],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'evaluate'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    (predict if args.stage == 'predict' else evaluate)(args.out.resolve())

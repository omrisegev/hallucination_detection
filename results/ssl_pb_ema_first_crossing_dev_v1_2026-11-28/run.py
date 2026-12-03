"""Compare two locked, one-for-one early-candidate swaps on ProcessBench dev.

Run `predict` first, then `evaluate`. Predict reads only the required unlabeled
cache fields and freezes the flags. Evaluate verifies the freeze before reading
gold. Use the same fresh `--out` directory for both stages to reproduce the run.
Neither stage fits parameters or reads the test split.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


OUT = Path(__file__).resolve().parent
REPLAY = OUT.parent / 'ssl_feature_diagnostics_v1_2026-11-26' / 'replay'
SOURCE = REPLAY / 'processbench_dev.npz'
GOLD = REPLAY / 'dev_inputs' / 'inputs' / 'processbench_gold.json'
SNAPSHOT = REPLAY / 'snapshot'

# EMA span=3 means alpha=2/(span+1)=0.5. Seed with the first score.
ALPHA = 0.5
ARMS = ('syncal', 'first_crossing', 'largest_jump')
BOOTSTRAP_DRAWS = 2000

os.environ['HD_ROOT'] = str(SNAPSHOT)
sys.path.insert(0, str(SNAPSHOT / 'results' / 'ssl_one_experiment_v1'))
import ssl_lib as L


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    serialized = json.dumps(data, indent=2, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as file:
        file.write(serialized)


def predict(parity, out):
    with np.load(SOURCE, allow_pickle=False) as cache:
        uids, offsets, score1, score2, gap, original = (
            cache[key] for key in ('uids', 'off', 'score1', 'score2', 'flags_gap', 'flags_final')
        )

    record = parity['benchmarks']['processbench']
    split = parity['development_masking']['processbench']
    uid_json = json.dumps(uids.tolist(), separators=(',', ':')).encode()
    assert hashlib.sha256(uid_json).hexdigest() == split['dev_uids_sha256'], 'Dev UID order differs'
    assert len(uids) == len(set(uids)) == record['n_answers'], 'Dev answer count differs'
    assert offsets.shape == (len(uids) + 1,) and offsets[0] == 0 and np.all(np.diff(offsets) > 0)
    assert offsets[-1] == record['n_steps']
    assert all(array.shape == (offsets[-1],) for array in (score1, score2, gap, original))
    assert np.isfinite(score1).all() and np.isfinite(score2).all() and gap.dtype == original.dtype == bool
    assert np.array_equal(gap, L.gap_flags(score1, offsets)), 'GAP replay differs'
    tau = record['tau_replayed']
    above_tau = score2 > tau
    assert np.array_equal(original, gap & above_tau), 'SynCal replay differs'

    flags = {name: original.copy() for name in ARMS}
    eligible_counts = np.zeros(len(uids), dtype=int)
    for answer, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        kept = np.flatnonzero(original[start:end])
        if not kept.size or kept[0] < 2:
            continue  # No earlier step can have a preceding score.
        anchor = start + kept[0]

        # Difference from the previous EMA; ranking this is equivalent to
        # ranking the positive EMA first difference by a constant factor.
        background = score1[start]
        jump = np.empty(anchor - start)
        for step in range(start + 1, anchor + 1):
            jump[step - start - 1] = score1[step] - background
            background = ALPHA * score1[step] + (1 - ALPHA) * background

        eligible = np.flatnonzero(
            ~gap[start + 1:anchor]
            & above_tau[start + 1:anchor]
            & (jump[:-1] > max(0.0, jump[-1]))
        )
        eligible_counts[answer] = eligible.size
        if eligible.size:
            winner_by_rule = {
                'first_crossing': eligible[0],
                'largest_jump': eligible[np.argmax(jump[eligible])],
            }
            for name, winner in winner_by_rule.items():
                flags[name][anchor] = False
                flags[name][start + 1 + winner] = True

    budget = np.add.reduceat(original.astype(int), offsets[:-1])
    before = L.pb_predict(original, offsets)
    for name in ARMS[1:]:
        proposed = flags[name]
        after = L.pb_predict(proposed, offsets)
        added = proposed & ~original
        removed = original & ~proposed
        assert np.array_equal(np.add.reduceat(proposed.astype(int), offsets[:-1]), budget), name
        assert np.array_equal(after >= 0, before >= 0) and np.all(after <= before), name
        assert not np.any(added & (gap | ~above_tau)), name
        assert np.array_equal(np.add.reduceat(added.astype(int), offsets[:-1]), eligible_counts > 0), name
        assert np.array_equal(np.flatnonzero(removed), offsets[:-1][after < before] + before[after < before]), name

    frozen = out / 'FROZEN_FLAGS.npz'
    manifest = out / 'FREEZE.json'
    with frozen.open('xb') as file:
        np.savez_compressed(file, uids=uids, offsets=offsets, eligible_counts=eligible_counts, **flags)
    dump(manifest, {
        'scope': 'complete ProcessBench dev; prediction stage reads no label fields',
        'setup_note': 'A few dev gold records were previewed to check schema. The swap rule and its defaults came from the preceding discussion.',
        'predict_command': [sys.executable, '-B', str(Path(__file__)), 'predict', '--out', str(out)],
        'source': str(SOURCE), 'source_sha256': sha(SOURCE), 'script_sha256': sha(Path(__file__)),
        'flags_sha256': sha(frozen), 'ema_span_steps': 3, 'alpha': ALPHA, 'syn_cal_tau': tau,
        'bootstrap_draws': BOOTSTRAP_DRAWS, 'bootstrap_seed': 20261118,
        'checks': 'PASS: exact GAP/SynCal replay, per-answer cardinality and gate, legal single earlier swap',
        'answers': len(uids), 'changed_per_rule': int((eligible_counts > 0).sum()),
        'multiple_eligible': int((eligible_counts > 1).sum()),
    })
    print(manifest.read_text())


def evaluate(parity, out):
    from run_analysis import pb_boot
    from ssl_stages import Boot

    frozen = out / 'FROZEN_FLAGS.npz'
    freeze = json.loads((out / 'FREEZE.json').read_text())
    assert sha(SOURCE) == freeze['source_sha256'], 'Source cache changed'
    assert sha(Path(__file__)) == freeze['script_sha256'], 'Frozen rule code changed'
    assert sha(frozen) == freeze['flags_sha256'], 'Frozen flags changed'
    with np.load(frozen, allow_pickle=False) as saved:
        uids, offsets = saved['uids'], saved['offsets']
        predictions = {name: L.pb_predict(saved[name], offsets) for name in ARMS}
    with np.load(SOURCE, allow_pickle=False) as cache:
        assert np.array_equal(cache['uids'], uids) and np.array_equal(cache['off'], offsets)
        labels, subsets, groups = (cache[key] for key in ('lab', 'sub', 'group'))
    records = json.loads(GOLD.read_text())
    gold = {row['uid']: row for row in records}
    assert len(records) == len(gold) == len(uids) and set(gold) == set(uids)
    for uid, label, subset, length in zip(uids, labels, subsets, np.diff(offsets)):
        row = gold[uid]
        assert (row['label'], row['subset'], row['n_steps']) == (label, subset, length), uid
        assert -1 <= label < length, uid

    pool = SimpleNamespace(lab=labels, sub=subsets)
    boot = Boot(groups, BOOTSTRAP_DRAWS, seed=freeze['bootstrap_seed'])
    error = labels >= 0
    hits = {name: error & (pred == labels) for name, pred in predictions.items()}
    point = {name: L.pb_metrics(pred, labels, subsets) for name, pred in predictions.items()}
    draws = {name: pb_boot(pool, pred, boot.W, boot.gi) for name, pred in predictions.items()}
    for name in ARMS:
        assert np.isclose(point[name]['average F1'], draws[name]['F1'][0], rtol=0, atol=1e-10)
    assert np.isclose(point['syncal']['average F1'], parity['benchmarks']['processbench']['final_metric'],
                      rtol=0, atol=1e-10), 'SynCal F1 replay differs'

    comparisons = {}
    for challenger, baseline in (('first_crossing', 'syncal'), ('largest_jump', 'syncal'),
                                 ('first_crossing', 'largest_jump')):
        rescued = int((hits[challenger] & ~hits[baseline]).sum())
        lost = int((hits[baseline] & ~hits[challenger]).sum())
        delta = draws[challenger]['F1'] - draws[baseline]['F1']
        comparisons[f'{challenger}_vs_{baseline}'] = dict(
            changed=int((predictions[challenger] != predictions[baseline]).sum()),
            rescued=rescued, lost=lost, net=rescued - lost, delta_f1=float(delta[0]),
            delta_f1_ci95=L.ci(delta),
        )
    result = {
        'scope': 'full, previously analyzed ProcessBench dev; paired point predictions',
        'n_checked': len(uids), 'n_population': len(uids), 'coverage_flag': '',
        'question_groups': len(boot.u), 'error_answers': int(error.sum()),
        'clean_answers': int((~error).sum()), 'clean_success': int(((~error) & (predictions['syncal'] < 0)).sum()),
        'gold_sha256': sha(GOLD), 'freeze': freeze,
        'evaluate_command': [sys.executable, '-B', str(Path(__file__)), 'evaluate', '--out', str(out)],
        'arms': {name: {'exact_first_errors': int(hits[name].sum()), 'metrics': point[name]} for name in ARMS},
        'paired_comparisons': comparisons,
    }
    dump(out / 'RESULT.json', result)
    print(json.dumps({key: ({name: [arm['exact_first_errors'], arm['metrics']['average F1']]
                             for name, arm in value.items()} if key == 'arms' else value)
                      for key, value in result.items() if key not in ('gold_sha256', 'freeze', 'evaluate_command')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'evaluate'))
    parser.add_argument('--out', type=Path, default=OUT)
    options = parser.parse_args()
    output = options.out.resolve()
    parity = json.loads((REPLAY / 'PARITY.json').read_text())
    assert parity['status'] == 'PASS' and parity['development_masking']['processbench']['all_dev_sides']
    (predict if options.stage == 'predict' else evaluate)(parity, output)

"""Replace the first sustained global crossing with the global change point.

Use the historical signed mean-shift objective on the whole global score
trace. For the hybrid, use its maximizing split as the window anchor even
when the anchor itself does not clear tau. The EMA replacement still must
clear tau, be before the original flag and have been omitted by GAP.

Run predict then evaluate. To replay, use the same empty --out directory for
both stages. Prediction reads no correctness labels.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.signal import lfilter


OUT = Path(__file__).resolve().parent
EMA = OUT.parent / 'ssl_pb_ema_first_crossing_dev_v1_2026-11-28'
PAIR = OUT.parent / 'ssl_pb_anchored_single_swap_dev_v1_2026-11-29'
PRIOR = OUT.parent / 'ssl_pb_ema_memory_dev_v1_2026-11-30'
EMA_META = json.loads((EMA / 'FREEZE.json').read_text())
SOURCE = Path(EMA_META['source'])
SNAPSHOT = SOURCE.parent / 'snapshot'
os.environ['HD_ROOT'] = str(SNAPSHOT)
sys.path.insert(0, str(SNAPSHOT / 'results' / 'ssl_one_experiment_v1'))
import ssl_lib as L

ARMS = ('syncal', 'pair_anchor_ema', 'change_point_alone', 'change_point_anchor_ema')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')
    print(path.read_text())


def change_point(scores):
    """Original cp_split objective, using the first maximizing split."""
    length = len(scores)
    if length < 2:
        return 0
    cumulative = np.cumsum(scores)
    left_count = np.arange(1, length)
    right_count = length - left_count
    left_mean = cumulative[:-1] / left_count
    right_mean = (cumulative[-1] - cumulative[:-1]) / right_count
    scaled_shift = np.sqrt(left_count * right_count / length) * (right_mean - left_mean)
    return int(np.argmax(scaled_shift)) + 1


def predict(out):
    source_sha = sha(SOURCE)
    assert source_sha == EMA_META['source_sha256']
    references = {}
    for path in (EMA, PAIR, PRIOR):
        meta = json.loads((path / 'FREEZE.json').read_text())
        source_flags = path / 'FROZEN_FLAGS.npz'
        assert meta['source_sha256'] == source_sha and sha(source_flags) == meta['flags_sha256']
        references[path.name] = meta['flags_sha256']
    with np.load(SOURCE, allow_pickle=False) as src:
        uids, offsets, within, global_risk, gap, baseline = (
            src[key] for key in ('uids', 'off', 'score1', 'score2', 'flags_gap', 'flags_final')
        )
    with np.load(EMA / 'FROZEN_FLAGS.npz', allow_pickle=False) as ema_ref, np.load(
        PAIR / 'FROZEN_FLAGS.npz', allow_pickle=False
    ) as pair, np.load(PRIOR / 'FROZEN_FLAGS.npz', allow_pickle=False) as prior:
        for ref in (ema_ref, pair, prior):
            assert np.array_equal(uids, ref['uids']) and np.array_equal(offsets, ref['offsets'])
            assert np.array_equal(baseline, ref['syncal'])
        pair_flags, bounds = pair['anchored'], pair['local_bounds']
        direct_flags = prior['global_change_point']
        unrestricted = L.pb_predict(ema_ref['first_crossing'], offsets)
        counts = ema_ref['eligible_counts']
    tau, alpha = EMA_META['syn_cal_tau'], EMA_META['alpha']
    above_tau = global_risk > tau
    assert np.array_equal(gap, L.gap_flags(within, offsets)) and np.array_equal(baseline, gap & above_tau)
    assert len(uids) == EMA_META['answers'] and np.all(np.diff(offsets) > 0)
    original = L.pb_predict(baseline, offsets)
    pair_pred, direct = L.pb_predict(pair_flags, offsets), L.pb_predict(direct_flags, offsets)
    proposed = baseline.copy()
    anchors = np.full(len(uids), -1)
    change_bounds = np.full((len(uids), 2), -1)
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        incumbent = original[i]
        if incumbent < 0:
            assert direct[i] == pair_pred[i] == -1
            continue
        anchor = anchors[i] = change_point(global_risk[start:end])
        expected_direct = anchor if anchor < incumbent and above_tau[start + anchor] else incumbent
        assert direct[i] == expected_direct, uids[i]
        left, right = max(0, anchor - 1), min(anchor + 3, end - start)
        change_bounds[i] = left, right
        if incumbent < 2:
            assert counts[i] == 0 and pair_pred[i] == incumbent
            continue
        trace = within[start:end]
        background, _ = lfilter([alpha], [1, alpha - 1], trace, zi=[(1 - alpha) * trace[0]])
        jumps = np.r_[0.0, trace[1:] - background[:-1]]
        candidates = np.arange(1, incumbent)
        eligible = candidates[
            ~gap[start + candidates] & above_tau[start + candidates]
            & (jumps[candidates] > max(0.0, jumps[incumbent]))
        ]
        assert len(eligible) == counts[i] and unrestricted[i] == (eligible[0] if eligible.size else incumbent)
        old_left, old_right = bounds[i]
        old_candidates = eligible[(eligible >= old_left) & (eligible < old_right)]
        assert pair_pred[i] == (old_candidates[0] if old_candidates.size else incumbent)
        local = eligible[(eligible >= left) & (eligible < right)]
        if local.size:
            proposed[start + incumbent] = False
            proposed[start + local[0]] = True

    arms = dict(zip(ARMS, (baseline, pair_flags, direct_flags, proposed)))
    budget = np.add.reduceat(baseline.astype(int), offsets[:-1])
    for name, mask in arms.items():
        assert np.array_equal(np.add.reduceat(mask.astype(int), offsets[:-1]), budget), name
        assert np.all(above_tau[mask]), name
    updated = L.pb_predict(proposed, offsets)
    swapped = updated < original
    assert np.all(updated <= original)
    added = np.flatnonzero(proposed & ~baseline)
    removed = np.flatnonzero(baseline & ~proposed)
    assert np.array_equal(added, offsets[:-1][swapped] + updated[swapped]) and np.all(~gap[added])
    assert np.array_equal(removed, offsets[:-1][swapped] + original[swapped])
    path = out / 'FROZEN_FLAGS.npz'
    with path.open('xb') as file:
        np.savez_compressed(file, uids=uids, offsets=offsets, anchors=anchors, change_bounds=change_bounds, **arms)
    save(out / 'FREEZE.json', {
        'n_answers': len(uids), 'source_sha256': source_sha, 'flags_sha256': sha(path),
        'script_sha256': sha(Path(__file__)), 'reference_flags_sha256': references,
        'n_swaps': int(swapped.sum()), 'prediction_code_read_gold': False,
        'checks': 'Exact historical split reports and pair-window EMA predictions; identical answer gates and budgets',
        'predict_command': [sys.executable, '-B', str(Path(__file__)), 'predict', '--out', str(out)],
    })


def evaluate(out):
    from run_analysis import pb_boot
    from ssl_stages import Boot

    frozen = out / 'FROZEN_FLAGS.npz'
    seal = json.loads((out / 'FREEZE.json').read_text())
    assert sha(frozen) == seal['flags_sha256'] and sha(SOURCE) == seal['source_sha256']
    assert sha(Path(__file__)) == seal['script_sha256']
    with np.load(SOURCE, allow_pickle=False) as src, np.load(frozen, allow_pickle=False) as masks:
        labels, subsets, groups = (src[key] for key in ('lab', 'sub', 'group'))
        assert np.array_equal(masks['uids'], src['uids']) and np.array_equal(masks['offsets'], src['off'])
        predictions = {name: L.pb_predict(masks[name], masks['offsets']) for name in ARMS}
    error = labels >= 0
    boot = Boot(groups, draws=2000, seed=20261118)
    pool = SimpleNamespace(lab=labels, sub=subsets)
    hits = {name: error & (pred == labels) for name, pred in predictions.items()}
    draws = {name: pb_boot(pool, pred, boot.W, boot.gi)['F1'] for name, pred in predictions.items()}
    saved = json.loads((PRIOR / 'RESULT.json').read_text())['arms']
    measure = {}
    for name, pred in predictions.items():
        f1 = L.pb_metrics(pred, labels, subsets)['average F1']
        assert np.isclose(f1, draws[name][0], rtol=0, atol=1e-10)
        exact = int(hits[name].sum())
        measure[name] = dict(exact=exact, f1=f1, clean_correct=int(((~error) & (pred < 0)).sum()),
                             swaps=int((pred < predictions['syncal']).sum()))
    for name, historical in zip(ARMS[:-1], ('syncal', 'anchored', 'global_change_point')):
        assert np.isclose(measure[name]['f1'], saved[historical]['f1'], rtol=0, atol=1e-10)
        assert measure[name]['exact'] == saved[historical]['exact_first_error']
    hybrid = 'change_point_anchor_ema'
    comparisons = {}
    for reference in ARMS[:-1]:
        rescued, lost = hits[hybrid] & ~hits[reference], hits[reference] & ~hits[hybrid]
        delta = draws[hybrid] - draws[reference]
        differs = predictions[hybrid] != predictions[reference]
        original = predictions['syncal']
        comparisons[reference] = dict(
            changed=int(differs.sum()), rescued=int(rescued.sum()), lost=int(lost.sum()),
            rescued_by_keeping_syncal=int((rescued & (predictions[hybrid] == original)).sum()),
            lost_by_keeping_syncal=int((lost & (predictions[hybrid] == original)).sum()),
            delta_f1=float(delta[0]), delta_f1_ci95=L.ci(delta),
        )
    save(out / 'RESULT.json', {
        'scope': 'Exploratory comparison on full previously analyzed ProcessBench dev',
        'n_checked': len(labels), 'n_population': seal['n_answers'], 'coverage_flag': '',
        'question_groups': len(boot.u), 'error_answers': int(error.sum()),
        'arms': measure, 'change_point_anchor_ema_vs': comparisons,
        'evaluate_command': [sys.executable, '-B', str(Path(__file__)), 'evaluate', '--out', str(out)],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('predict', 'evaluate'))
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    (predict if args.stage == 'predict' else evaluate)(args.out.resolve())

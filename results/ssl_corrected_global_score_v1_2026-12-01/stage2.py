"""Stage 2 of PROTOCOL.md (tag corrected-global-stage2): the one labelled look at the frozen TEST predictions.

run.py stays byte-identical to its Stage 0 hash (FREEZE.json), so this separate script scores the test side with the
functions Stage 1 used: RA.score_flags, RA.diff_ci, Pos.Boot (2,000 draws, seed 20261118), L.pb_predict and the review
folder's independent ProcessBench F1. Labels come from the archived loader ssl_data.load_pool on the full inputs, as in
the Nov 19 phase-2 scripts. No arm, threshold or endpoint is chosen here.

  check-dev   Gate; computes no test metric. The loader's dev slice must equal the Stage 1 label arrays, and the frozen
              dev predictions re-scored through the test code path must equal RESULT_DEV.json.
  test        Stage 2, once. Repeats every gate, scores the two reference arms first and checks them against their
              archived test numbers (SynCal 2026-11-19, change point 2026-11-30), then scores the new arms and writes
              RESULT_TEST.json with the verdict the protocol fixed in advance.

Run with the main venv and -B:  .venv/bin/python -B results/ssl_corrected_global_score_v1_2026-12-01/stage2.py check-dev
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = ROOT / 'results'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load('corrected_global_run', HERE / 'run.py')     # Stage 0/1 script; its hash is checked against FREEZE.json
Pos, L, D, RA = G.Pos, G.L, G.D, G.RA
sys.path.insert(0, str(G.REVIEW))
from pbstats import pb_f1  # noqa: E402  independent F1 implementation from the review folder

INPUT = G.DIAG / 'inputs'
GOLD = RESULTS / 'prm_boost_processbench_v1' / 'local' / 'processbench_gold.json'
GOLD_MANIFEST = RESULTS / 'prm_boost_processbench_v1' / 'inputs' / 'INPUT_MANIFEST.json'
PRMB_LABELS = INPUT / 'metadata' / 'prmbench_C_labels.json'
ARCHIVED = {'processbench': G.SYNCAL_OUT / 'PHASE2_TEST_RESULT.json', 'prmbench': G.SYNCAL_OUT / 'PRMB_PHASE2_TEST_RESULT.json'}
HOLDOUT_RESULT = G.HOLDOUT / 'RESULT.json'
CONTRASTS = (('corrected_global', 'syncal_frozen'), ('corrected_global_change_point', 'corrected_global'),
             ('corrected_global_change_point', 'syncal_change_point'), ('corrected_global', 'corrected_global_mean'),
             ('syncal_change_point', 'syncal_frozen'))
REFERENCE_ARMS = ('syncal_frozen', 'syncal_change_point')
SCORES = ('score_original', 'score_corrected', 'score_mean')
MARGIN = -0.50
ROUNDED = 5.00001e-5                                   # archived phase-2 results are rounded to 4 decimals
CHECK = HERE / 'STAGE2_DEV_CHECK.json'
RESULT = HERE / 'RESULT_TEST.json'


def commit_of(tag):
    return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', f'{tag}^{{commit}}'], capture_output=True, text=True,
                          check=True).stdout.strip()


def gates():
    """Frozen script, protocol, predictions and label inputs are exactly the ones sealed before any test label."""
    freeze = json.loads((HERE / 'FREEZE.json').read_text())
    assert G.sha(HERE / 'run.py') == freeze['script_sha256'], 'run.py changed after Stage 0'
    assert G.sha(HERE / 'PROTOCOL.md') == G.PROTOCOL_SHA256 == freeze['protocol_sha256'], 'PROTOCOL.md changed'
    for bench, meta in freeze['benchmarks'].items():
        for side in ('dev', 'test'):
            assert G.sha(HERE / f'FROZEN_{bench}_{side}.npz') == meta['sides'][side]['sha256'], (bench, side)
    download = json.loads((INPUT / 'DOWNLOAD_MANIFEST.json').read_text())
    expected = {Path(row['local']).name: row['sha256'] for row in download['files']}
    inputs = [G.FULL_SPLIT, PRMB_LABELS, *(G.FULL_STEPS / f'STEPS_{bench}_C.npz' for bench in G.TAU)]
    assert G.FULL_SPLIT.parent == PRMB_LABELS.parent and G.FULL_STEPS == INPUT / 'steps'
    for path in inputs:
        assert G.sha(path) == expected[path.name], path
    assert G.sha(GOLD) == json.loads(GOLD_MANIFEST.read_text())['sha256'][GOLD.name], GOLD
    commits = {tag: commit_of(tag) for tag in ('corrected-global-stage0', 'corrected-global-stage1')}
    assert commits['corrected-global-stage0'] == freeze['stage0_commit']
    hashes = {str(path.relative_to(ROOT)): G.sha(path) for path in (*inputs, GOLD)}
    return freeze, commits, hashes


def labels(bench, side):
    """Archived loader on the full inputs, then this side's answers: the derivation of the Stage 1 label arrays."""
    split = json.loads(G.FULL_SPLIT.read_text())
    gold = {row['uid']: row for row in json.loads(GOLD.read_text())} if bench == 'processbench' else None
    rows = json.loads(PRMB_LABELS.read_text()) if bench == 'prmbench' else None
    pool = D.load_pool(INPUT, bench, 'C', split, gold, rows)
    part = pool.subset(pool.side == side)
    if bench == 'processbench':
        lab, err, keep, sub = part.lab, part.wrong_step, np.ones(part.off[-1], bool), part.sub
    else:
        err, keep, sub = part.err, part.keep, np.full(part.n, '')
        lab = np.array([int(np.flatnonzero(err[a:b])[0]) if err[a:b].any() else -1
                        for a, b in zip(part.off[:-1], part.off[1:])], dtype=np.int64)
    return SimpleNamespace(bench=bench, n=part.n, uids=part.uids, off=part.off, lab=lab, sub=sub,
                           err=err.astype(bool), keep=keep.astype(bool), group=part.group)


class Side:
    """Frozen predictions of one benchmark side, scored exactly as Stage 1 scored dev."""

    def __init__(self, bench, side, info):
        self.bench, self.info = bench, info
        self.data = labels(bench, side)
        with np.load(HERE / f'FROZEN_{bench}_{side}.npz', allow_pickle=False) as frozen:
            self.frozen = {key: frozen[key] for key in frozen.files}
        assert np.array_equal(self.frozen['uids'], self.data.uids) and np.array_equal(self.frozen['off'], self.data.off)
        self.boot = Pos.Boot(self.data.group, draws=G.DRAWS, seed=G.SEED)
        self.metric = 'F1' if bench == 'processbench' else 'PRMScore'
        self.scores, self.arms, self.preds = {}, {}, {}

    def arm(self, name):
        data, flags = self.data, self.frozen[name].astype(bool)
        pred = L.pb_predict(flags, data.off)
        score = RA.score_flags(data, flags, self.boot.W, self.boot.gi, pred)
        arm = RA.strip(score)
        arm['threshold'] = self.info['thresholds'][name] if name in self.info['thresholds'] else None
        arm[f'{self.metric}_ci'] = L.ci(score['_boot'][self.metric])
        if self.bench == 'processbench':
            error = data.lab >= 0
            arm['exact'] = int((error & (pred == data.lab)).sum())
            arm['clean'] = int((~error & (pred < 0)).sum())
            arm['opened'] = int((pred >= 0).sum())
            independent = pb_f1(pred, data.lab, data.sub)
            assert abs(independent - arm['F1']) < 1e-9, (name, independent, arm['F1'])
            per = L.pb_metrics(pred, data.lab, data.sub)
            arm['per_subset'] = {sub: dict(F1=per[sub]['F1'], error_acc=per[sub]['TPR'], clean_acc=per[sub]['TNR'],
                                           n_error=int(((data.sub == sub) & error).sum()),
                                           n_clean=int(((data.sub == sub) & ~error).sum())) for sub in L.SUBSETS}
        self.scores[name], self.arms[name], self.preds[name] = score, arm, pred
        return arm

    def contrasts(self):
        data = self.data
        deltas = {f'{a}_vs_{b}': RA.diff_ci(self.scores[a], self.scores[b], self.metric) for a, b in CONTRASTS}
        rescues = {}
        if self.bench == 'processbench':
            error = data.lab >= 0
            for a, b in CONTRASTS:
                rescued = error & (self.preds[a] == data.lab) & (self.preds[b] != data.lab)
                lost = error & (self.preds[b] == data.lab) & (self.preds[a] != data.lab)
                rescues[f'{a}_vs_{b}'] = dict(
                    rescued=int(rescued.sum()), lost=int(lost.sum()),
                    rescued_by_gold_step=np.bincount(np.minimum(data.lab[rescued], 9), minlength=10).tolist(),
                    lost_by_gold_step=np.bincount(np.minimum(data.lab[lost], 9), minlength=10).tolist())
            positive = error
        else:
            positive = G.counts(data.err, data.off) > 0
        gap = self.frozen['gap'].astype(bool)
        auc = {key: G.answer_auc(G.answer_max(gap, self.frozen[key], data.off), positive) for key in SCORES}
        return deltas, rescues, auc


def close(got, want, where):
    if want is None or isinstance(want, (bool, int, str)):
        assert got == want, (where, got, want)
    elif isinstance(want, list):
        assert len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want)):
            close(g, w, f'{where}[{i}]')
    else:
        assert abs(float(got) - float(want)) <= 1e-9, (where, got, want)


def check_dev():
    assert not CHECK.exists(), 'dev check already recorded'
    freeze, commits, hashes = gates()
    stage1 = json.loads((HERE / 'RESULT_DEV.json').read_text())
    record = dict(scope='Stage 2 gate on dev: archived loader and test scoring path reproduce Stage 1; no test metric',
                  script_sha256=G.sha(Path(__file__)), result_dev_sha256=G.sha(HERE / 'RESULT_DEV.json'),
                  commits=commits, inputs_sha256=hashes, compared={})
    for bench in G.TAU:
        side = Side(bench, 'dev', freeze['benchmarks'][bench]['sides']['dev'])
        names = ('uids', 'off', 'lab', 'sub', 'err', 'keep', 'group')
        with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as replay:
            for key in names:
                assert np.array_equal(getattr(side.data, key), replay[key]), (bench, key)
        for name in G.ARMS:
            side.arm(name)
        deltas, rescues, auc = side.contrasts()
        want = stage1['benchmarks'][bench]
        assert (want['n_answers'], want['n_groups']) == (side.data.n, len(side.boot.u)), bench
        values = 0
        for name in G.ARMS:
            for key, value in want['arms'][name].items():
                close(side.arms[name][key], value, (bench, name, key))
                values += 1
        for key, value in deltas.items():
            close(value['delta'], want['deltas'][key]['delta'], (bench, key))
            close(value['ci'], want['deltas'][key]['ci'], (bench, key))
        for key, value in rescues.items():
            assert value == want['rescues'][key], (bench, key)
        for key in SCORES:
            close(auc[key], want['answer_level_auc'][key], (bench, key))
        record['compared'][bench] = dict(label_arrays=list(names), arm_values=values, contrasts=len(deltas),
                                         rescue_tables=len(rescues), answer_level_auc=len(SCORES))
        print(bench, 'dev check PASS', record['compared'][bench], flush=True)
    record['status'] = 'PASS'
    G.save_json(CHECK, record)
    print('Stage 2 dev gate complete: STAGE2_DEV_CHECK.json written')


def reference_parity(bench, side, holdout):
    """The two reference arms were evaluated on this test side before the protocol; reproduce those numbers."""
    archived = json.loads(ARCHIVED[bench].read_text())['full']
    syncal = side.arms['syncal_frozen']
    checks = []
    if bench == 'processbench':
        for key in ('F1', 'err_acc', 'clean_acc'):
            assert abs(syncal[key] - archived['C'][key]) <= ROUNDED, key
        assert np.allclose(syncal['F1_ci'], archived['C']['F1_ci'], rtol=0, atol=ROUNDED)
        assert archived['n_answers'] == side.data.n
        checks.append('syncal_frozen reproduces the 2026-11-19 PB test F1, accuracies and bootstrap interval')
        for name, old in (('syncal_frozen', 'syncal'), ('syncal_change_point', 'change_point_alone')):
            arm, past = side.arms[name], holdout['arms'][old]
            assert abs(arm['F1'] - past['f1']) < 1e-9 and (arm['exact'], arm['clean']) == (past['exact'], past['clean_correct']), name
        error = side.data.lab >= 0
        assert (int(error.sum()), int((~error).sum()), len(side.boot.u)) == (
            holdout['error_answers'], holdout['clean_answers'], holdout['question_groups'])
        checks.append('syncal_frozen and syncal_change_point reproduce the 2026-11-30 PB test F1, exact and clean counts')
    else:
        for key in ('PRMScore', 'TPR_err', 'FPR_err', 'flag_rate'):
            assert abs(syncal[key] - archived['C'][key]) <= ROUNDED, key
        assert np.allclose(syncal['PRMScore_ci'], archived['C']['PRMScore_ci'], rtol=0, atol=ROUNDED)
        assert (archived['n_answers'], archived['n_groups']) == (side.data.n, len(side.boot.u))
        checks.append('syncal_frozen reproduces the 2026-11-19 PRMBench test PRMScore, TPR, FPR, flag rate and interval')
    return checks


def test():
    assert not RESULT.exists(), 'Stage 2 already ran: the test side is evaluated once'
    check = json.loads(CHECK.read_text())
    assert check['status'] == 'PASS' and check['script_sha256'] == G.sha(Path(__file__)), 'run check-dev with this script first'
    freeze, commits, hashes = gates()
    assert check['commits'] == commits and check['inputs_sha256'] == hashes
    holdout = json.loads(HOLDOUT_RESULT.read_text())
    result = dict(scope='Stage 2: test side, single declared look; retrospective evidence (both test sides were used '
                        'before), not untouched confirmation', protocol_sha256=G.PROTOCOL_SHA256,
                  freeze_sha256=G.sha(HERE / 'FREEZE.json'), dev_check_sha256=G.sha(CHECK),
                  script_sha256=G.sha(Path(__file__)), commits=commits, inputs_sha256=hashes, benchmarks={})
    for bench in G.TAU:
        info = freeze['benchmarks'][bench]['sides']['test']
        side = Side(bench, 'test', info)
        assert (side.data.n, int(side.data.off[-1])) == G.TEST_SIZES[bench]
        for name in REFERENCE_ARMS:                   # reference arms first, checked before any new arm is scored
            side.arm(name)
        checks = reference_parity(bench, side, holdout)
        for name in G.ARMS:
            if name not in side.arms:
                side.arm(name)
        assert {name: side.arms[name]['opened'] if bench == 'processbench' else int(side.frozen[name].sum())
                for name in G.ARMS} == info['units'], 'frozen flag counts changed'
        deltas, rescues, auc = side.contrasts()
        result['benchmarks'][bench] = dict(metric=side.metric, n_answers=side.data.n, n_steps=int(side.data.off[-1]),
                                           n_groups=len(side.boot.u), k=info['k'], transfer=info['transfer'],
                                           checks=checks, arms=side.arms, deltas=deltas, rescues=rescues,
                                           answer_level_auc=auc)
    pb = result['benchmarks']['processbench']['deltas']['corrected_global_vs_syncal_frozen']
    prmb = result['benchmarks']['prmbench']['deltas']['corrected_global_vs_syncal_frozen']
    if pb['delta'] <= 0 or prmb['ci'][0] <= MARGIN:
        verdict = 'did not transfer: write NEGATIVE_RESULT.md'
    elif pb['ci'][0] > 0:
        verdict = 'primary passes: candidate SynCal-corrected-global-v1 with retrospective test support'
    else:
        verdict = 'promising, unconfirmed: ProcessBench point estimate above 0, interval includes 0'
    result['primary'] = dict(processbench=pb, prmbench=prmb, prmbench_margin=MARGIN,
                             processbench_lower_above_0=bool(pb['ci'][0] > 0),
                             prmbench_lower_above_margin=bool(prmb['ci'][0] > MARGIN), verdict=verdict)
    G.save_json(RESULT, result)
    for bench, values in result['benchmarks'].items():
        metric = values['metric']
        print(bench, {name: round(arm[metric], 2) for name, arm in values['arms'].items()}, flush=True)
        print(bench, {key: (round(v['delta'], 2), [round(x, 2) for x in v['ci']]) for key, v in values['deltas'].items()},
              flush=True)
    print('verdict:', verdict)
    print('Stage 2 complete: RESULT_TEST.json written')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('check-dev', 'test'))
    check_dev() if parser.parse_args().command == 'check-dev' else test()

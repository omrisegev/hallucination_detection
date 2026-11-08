"""An answer-level "error / no error" gate for GSP on ProcessBench, from un-normalized features (Omri, 2026-11-09).

Design fixed before the run (this docstring). ProcessBench, 4 PRMs, one cell = one PRM. Development evidence.
Frozen C4.U is run unchanged; its rank and posterior give the location inside an answer. Only the gate is new.

1. Upper bound (labels, diagnostic only): an ORACLE gate (open iff the answer truly contains an error) with each
   location rule. It says how much F1 a perfect gate could buy, and how much is lost in the location.
2. Label-free gate. Per answer, from the un-normalized (global) values, never the per-answer z:
     PRM log-odds risk: max and mean over the answer's steps;
     each of the 16 channels: max and mean of C4-oriented global rank->normal value (digit channels: active steps);
     log number of steps.
   Each answer feature -> rank->normal over the cell's answers. A 2-component Gaussian mixture with FULL covariance
   (sklearn, n_init 10, seed 0) - full covariance so the features need not be independent within a class (Step 523's
   estimation problem). The "error" component is the one with the higher mean PRM max risk (PRM-anchored, as in C4.U).
   Gate open iff P(error component) > .5.
3. Location rules when the gate is open:
     GSP count   k = max(1, round(sum of C4.U posteriors)), top k by C4.U rank, earliest of them
     GSP top-1   the step with the highest C4.U rank
     PRM         the first step with reward < .5, else the step with the highest PRM risk
   References: PRM native; GSP with the PRM's gate and count (Step 521).
Gate quality: answer-level accuracy on erroneous / correct answers, against the PRM's own gate (any reward < .5).

    python run.py      -> RESULTS.json, run.log   (tables.py -> TABLES.md)
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
_argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location('gap0_run', WT / 'results/gsp_gap0_v1/run.py')
G0 = importlib.util.module_from_spec(_s); sys.modules['gap0_run'] = G0; _s.loader.exec_module(G0)
sys.argv = _argv
FU, PB, PM, AR = G0.FU, G0.PB, G0.PB.PM, G0.AR
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']


def rank_normal(x):
    return ndtri((rankdata(x) - .5) / len(x))


def answer_features(D, G, act3, sign):
    off = D['off']; risk = D['PRM']; cols, names = [], []
    seg = lambda v, f: np.array([f(v[a:b]) if b > a else 0. for a, b in zip(off[:-1], off[1:])])
    cols += [seg(risk, np.max), seg(risk, np.mean)]; names += ['PRM risk max', 'PRM risk mean']
    for j, nm in enumerate(AR.N16):
        v = sign[j + 2] * G[:, j]
        if nm in AR.DIG:
            a3 = act3[:, AR.DIG.index(nm)]
            mx = np.array([v[a:b][a3[a:b]].max() if a3[a:b].any() else 0. for a, b in zip(off[:-1], off[1:])])
            mn = np.array([v[a:b][a3[a:b]].mean() if a3[a:b].any() else 0. for a, b in zip(off[:-1], off[1:])])
        else:
            mx, mn = seg(v, np.max), seg(v, np.mean)
        cols += [mx, mn]; names += [f'{nm} max', f'{nm} mean']
    cols.append(np.log(np.diff(off))); names.append('log n steps')
    return np.column_stack([rank_normal(c) for c in cols]), names


def gate_gmm(F):
    gm = GaussianMixture(2, covariance_type='full', n_init=10, random_state=0).fit(F)
    post = gm.predict_proba(F); err = int(np.argmax(gm.means_[:, 0]))    # column 0 = PRM risk max
    return post[:, err], dict(weights=gm.weights_.tolist(), error_component=err, converged=bool(gm.converged_),
                              mean_prm_max=gm.means_[:, 0].tolist())


def locations(D, g):
    off = D['off']; na = len(off) - 1
    kc = np.maximum(1, np.rint(np.add.reduceat(g['posterior'], off[:-1])).astype(int))
    loc = {'GSP count': PB.topk_first(off, g['rank'], kc), 'GSP top-1': PB.topk_first(off, g['rank'], np.ones(na, int))}
    first_nat = PB.preds_from_flags(off, D['native']); top_prm = PB.topk_first(off, D['PRM'], np.ones(na, int))
    loc['PRM'] = np.where(first_nat >= 0, first_nat, top_prm)
    return loc


def gated(open_, loc):
    return np.where(open_, loc, -1)


def gate_quality(open_, labels):
    e = labels != -1
    return dict(open_share=float(open_.mean()), acc_on_erroneous=float(100 * open_[e].mean()),
                acc_on_correct=float(100 * (~open_[~e]).mean()))


def run(prm):
    t0 = time.time(); L = G0.load('processbench', prm); D = L['D']; off = D['off']
    g = FU.c4u(L['c'], L['X'], L['ab'])
    loc = locations(D, g); lab = D['labels']; truth = lab != -1
    prm_gate = np.add.reduceat(D['native'].astype(int), off[:-1]) > 0
    F, fnames = answer_features(D, L['G'], L['act3'], g['c4_sign'])
    p_err, ginfo = gate_gmm(F); gmm_gate = p_err > .5
    P = {'PRM native': PB.preds_from_flags(off, D['native']), 'GSP, PRM gate + count (Step 521)': PB.nc_preds(D, g['rank'])[0]}
    for gn, gate_ in (('oracle gate', truth), ('PRM gate', prm_gate), ('GMM gate', gmm_gate)):
        for ln, l in loc.items():
            P[f'{gn} | {ln}'] = gated(gate_, l)
    rows = {k: PB.metrics(D, v) for k, v in P.items()}
    for k in rows:
        rows[k]['access'] = 'oracle (labels, upper bound)' if k.startswith('oracle') else 'label-free'
    pairs = [(f'GMM gate | {ln}', 'PRM native') for ln in loc] + [(f'GMM gate | {ln}', 'GSP, PRM gate + count (Step 521)') for ln in loc]
    B = PB.boot(D, PB.clusters(D['uids']), P, pairs)
    out = dict(rules=rows, bootstrap=B, gmm=ginfo, gate_quality={'oracle': gate_quality(truth, lab), 'PRM gate': gate_quality(prm_gate, lab),
                                                                  'GMM gate': gate_quality(gmm_gate, lab)},
               features=fnames, true_error_share=float(truth.mean()))
    print(prm, f'{time.time() - t0:.0f}s', {k: round(v['avg_f1'], 1) for k, v in rows.items()},
          {k: (round(v['acc_on_erroneous'], 1), round(v['acc_on_correct'], 1)) for k, v in out['gate_quality'].items()}, flush=True)
    return out


def main():
    R = {'note': 'ProcessBench, development evidence. Oracle rows use labels and are upper bounds, not methods.',
         'cells': {p: run(p) for p in PRMS}}
    (HERE / 'RESULTS.json').write_text(json.dumps(R, indent=1, default=float))
    print('DONE')


if __name__ == '__main__':
    main()

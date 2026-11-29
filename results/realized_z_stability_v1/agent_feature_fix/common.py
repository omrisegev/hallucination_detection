"""Shared loader + metrics for the feature-fix study (CPU). Channel columns in raw16: chosen_surprisal=2, realized_z=11, realized_drv=12."""
import json, sys, pickle
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1')); sys.path.insert(0, str(ROOT / 'results/realized_z_stability_v1/readout_calib'))
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA  # noqa
from calib import W, GOLD, first_wrong, strata, sauc  # noqa
from calib_within import within_auc  # noqa
CS, RZ, RD = 2, 11, 12
TN = ['q15_H1', 'q15_VE1', 'chosen_surprisal', 'logprob_margin', 'true_tail50', 'energy_level', 'energy_innovation',
      'top15_turnover', 'top50_js', 'dominant_freq16', 'bocpd_p0']


def load_all():
    cache = HERE / '_pools.pkl'
    if cache.exists(): return pickle.load(open(cache, 'rb'))
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json')); out = {}
    for bench in ('processbench', 'prmbench'):
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        edges = np.quantile(np.log(np.maximum(C.ntok, 1)), [1 / 3, 2 / 3])
        for side in ('dev', 'test'): out[bench, 'C', side] = (C.subset(C.side == side), edges)
        for V in ('V6', 'V7', 'V8'):
            P = SD.load_pool(W, bench, V, split); out[bench, V, 'dev'] = (P.subset(P.side == 'dev'), edges)
    pickle.dump(out, open(cache, 'wb'), protocol=4)
    return out


def feat_metrics(P, edges, x):
    fw = first_wrong(P); m = strata(P, fw, edges)
    return dict(sauc=float(sauc(x, *m)), wauc=within_auc(x, P.off, fw))


def answer_index(P):
    return np.repeat(np.arange(P.n), np.diff(P.off))

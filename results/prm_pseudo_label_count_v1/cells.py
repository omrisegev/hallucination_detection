"""Cell loader for prm_pseudo_label_count_v1 (PROTOCOL.md section 1). Reuses the existing loaders; no copies.

load(bench, prm) -> dict with
  label-free inputs : off, p, V, X (standardized G16), groups (one per answer), rank (frozen C4.U), c4u (its output)
  evaluation handle : ev = the loader's full dict (c, ans_eval, wk, D, X R1 ...). Stage B must not read labels from it.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
_argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location('abs_pb', WT / 'results/absolute_score_v1/run.py')
AB = importlib.util.module_from_spec(_s); sys.modules['abs_pb'] = AB; _s.loader.exec_module(AB)
sys.argv = _argv
G0 = AB.G0; PB, RX, FU, E = G0.PB, G0.RX, G0.FU, G0.E
sys.path.insert(0, str(HERE))
import estimators as ES  # noqa: E402

BENCHES = ['prmbench', 'processbench', 'hard2verify']
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
BN = {'prmbench': 'PRMBench', 'processbench': 'ProcessBench', 'hard2verify': 'Hard2Verify'}
PN = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}


def load(bench, prm):
    L = G0.load(bench, prm); c = L['c']; off = np.asarray(c.off, np.int64)
    if bench == 'processbench':
        D = L['D']; p = 1. - D['r']; groups = PB.clusters(D['uids'])
    elif bench == 'prmbench':
        p = 1. - c.extra['reward']; groups = np.asarray(c.groups)
    else:
        p = np.asarray(c.arms['PRMPROB'], float); groups = np.asarray(c.groups)
    assert len(groups) == len(off) - 1 and len(p) == off[-1]
    r = FU.c4u(c, L['X'], L['ab'])
    return dict(bench=bench, prm=prm, off=off, p=p, V=p > .5, X=ES.standardize(np.asarray(L['G'], float)),
                groups=groups, rank=r['rank'], c4u=r, ev=L)

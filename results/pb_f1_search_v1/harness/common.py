"""Shared loader for the agentX1 checks (dev side only). Mirrors gate_dev.py exactly up to the answer score sC.

Run from $WS with HD_ROOT=$WS/hd. Nothing here reads test-side answers: every pool is subset to side == 'dev'
before any score is computed.
"""
import json, sys
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
CODE = WS / 'code'
WDIR = WS / 'W'
GOLD = WDIR / 'processbench_gold.json'
OUT = WS / 'agentX1' / 'out'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(CODE))

import ssl_data as D  # noqa: E402
import ssl_lib as L  # noqa: E402
import ssl_stages as S  # noqa: E402
import run_analysis as RA  # noqa: E402

ONE = np.ones(16)


def load_dev(bench, draws=2000, with_cond=False):
    """gate_dev.py path: dev C pool, top10 readout, step L-SML (s0), GAP flags (f0), answer model (M = 1), sC."""
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    C = D.load_pool(WDIR, bench, 'C', split, gold, labels)
    Cd = C.subset(C.side == 'dev')
    assert set(Cd.side) == {'dev'}
    rawC = D.readout(Cd)
    bd = S.Boot(Cd.group, draws)          # same seed as gate_dev.py (20261118)
    gid = bd.gi
    ev0, s0, f0, X0 = S.step_eval(Cd, rawC, bd if with_cond else None, gid if with_cond else None)
    AM = S.AnswerModel(Cd, rawC, s0)
    FC, SsC, simC, sgC = RA.feats(AM, Cd, rawC, ONE)
    AM.fit_fusion(FC)
    sC = AM.score(FC)
    return dict(bench=bench, Cd=Cd, rawC=rawC, bd=bd, gid=gid, ev0=ev0, s0=s0, f0=f0, X0=X0, AM=AM, FC=FC, sC=sC,
                sgC=sgC, n=np.diff(Cd.off))


def rank_open(score, share):
    """RA.gate_open (open the top round(share * n) answers, stable argsort on -score)."""
    return RA.gate_open(np.asarray(score, float), share)


def r(x, k=4):
    return RA.rnd(x, k)

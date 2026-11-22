"""CROP-style labelled threshold vs SynCal on the same score (descriptive, 2026-11-23).

CROP (arXiv 2605.30085v2) sets one global threshold lambda on a step-risk score with a LABELLED calibration split:
the largest lambda (on a grid of 201 calibration-score quantiles) with (1 + #calibration answers whose kept prefix
contains an annotated error) / (n + 1) <= alpha. The kept prefix is the steps before the first step with risk > lambda.
Here the risk score is our head-2 global step score sg; the calibration split is the labelled DEV side; evaluation is
the TEST side (already used by the frozen runs). SynCal = rule C (GAP candidates AND sg > tau, tau from the synthetic
pairs, no labels); its kept prefix is the steps before its first flag.
Reported: kept prefix share, prefix risk, ProcessBench F1 of the first-crossing prediction, and CROP at the alpha that
matches SynCal's own realised risk.
"""
import json, sys
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
sys.path.insert(0, str(WS / 'agentX1'))
from common import load_dev, RA, L, D, WDIR, GOLD  # noqa: E402


def first_cross(score_or_flags, off, lam=None):
    """Index of the first step with score > lam (or first True flag); -1 if none."""
    out = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        v = score_or_flags[a:b] > lam if lam is not None else score_or_flags[a:b]
        f = np.flatnonzero(v)
        if len(f): out[j] = int(f[0])
    return out


def first_error(P):
    """First annotated error step per answer (-1 none)."""
    if P.bench == 'processbench':
        return np.asarray(P.lab).copy()
    return first_cross((P.err & P.keep).astype(bool), P.off)


def kept_risk(pred, fe, n):
    M = np.where(pred >= 0, pred, n)                     # steps kept before the first crossing
    return float(np.mean(M / n)), float(np.mean((fe >= 0) & (fe < M)))


def crop_lambda(sg, P, alpha, grid):
    fe = first_error(P); n = len(fe); best = None
    for lam in sorted(grid):                             # increasing lambda -> longer prefix -> more risk
        pred = first_cross(sg, P.off, lam); M = np.where(pred >= 0, pred, np.diff(P.off))
        bad = int(np.sum((fe >= 0) & (fe < M)))
        if (1 + bad) / (n + 1) <= alpha: best = lam
    return best


def main():
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    RES = {}
    for bench, ph in (('processbench', 'PHASE1_TEST_FLAGS.npz'), ('prmbench', 'PRMB_PHASE1_TEST_FLAGS.npz')):
        B = load_dev(bench, draws=10); Cd = B['Cd']
        sgd = B['sgC'] * (1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.)
        C = D.load_pool(WDIR, bench, 'C', split, gold, labels); T = C.subset(C.side == 'test')
        P = np.load(OUT / ph); assert (P['uids'] == T.uids).all()
        sgT = P['sgT']; nT = np.diff(T.off); feT = first_error(T)
        grid = np.quantile(sgd, np.linspace(0, 1, 201))
        rows = {}
        predC = first_cross(P['flagsC'].astype(bool), T.off)
        k, r = kept_risk(predC, feT, nT)
        rows['SynCal (no labels)'] = dict(kept=k, risk=r, alpha=None, lam=None)
        alphas = [0.05, 0.10, 0.20, round(r, 3)]
        for a in alphas:
            lam = crop_lambda(sgd, Cd, a, grid)
            pred = first_cross(sgT, T.off, lam) if lam is not None else np.zeros(T.n, int)
            k2, r2 = kept_risk(pred, feT, nT)
            rows[f'CROP alpha={a}'] = dict(kept=k2, risk=r2, alpha=a, lam=None if lam is None else float(lam), pred=pred)
        if bench == 'processbench':
            for name, v in rows.items():
                pred = predC if name.startswith('SynCal') else v['pred']
                m = L.pb_metrics(pred, T.lab, T.sub); v.update(F1=m['average F1'], err_acc=m['error acc (macro)'], clean_acc=m['clean acc (macro)'])
        for v in rows.values(): v.pop('pred', None)
        RES[bench] = dict(n_test=int(T.n), calibration='dev side, labelled', rows=rows)
        print(bench); [print('  ', n_, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}) for n_, v in rows.items()]
    json.dump(RA.rnd(RES, 4), open(OUT / 'CROP_COMPARE.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

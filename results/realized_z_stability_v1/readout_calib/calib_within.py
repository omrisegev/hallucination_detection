"""Readout calibration aimed at the GAP metric: the planted wrong step should get the highest score in its answer.
Objective = mean within-answer AUC (planted step k vs every other step of the same answer), synthetic V6/V7/V8 dev,
PB + PRMBench (6 cells, equal weight). No real label is read for the choice.
 A  per channel: readout (and orientation) maximizing the channel's own objective.
 B  joint: coordinate descent over the 11 channels, objective = within-AUC of the FUSED score (R0 -> L-SML), start Top10.
Output WITHIN_SELECTION.json."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1'))
import ssl_data as SD, ssl_lib as L  # noqa: E402
from calib import W, CANDS  # noqa: E402
SYN = ('V6', 'V7', 'V8')


def within_auc(x, off, k):
    """Mean over answers of AUC(step k vs the other steps): (rank of x_k among the answer - 1) / (n - 1), ties half."""
    v = []
    for a, b, kk in zip(off[:-1], off[1:], k):
        n = b - a
        if n < 2 or kk < 0: continue
        seg = x[a:b]; xk = seg[kk]
        v.append(((seg < xk).sum() + .5 * ((seg == xk).sum() - 1)) / (n - 1))
    return float(np.mean(v))


def load_syn():
    split = json.load(open(W / 'inputs/SPLIT.json')); out = []
    for bench in ('processbench', 'prmbench'):
        for V in SYN:
            P = SD.load_pool(W, bench, V, split); P = P.subset(P.side == 'dev')
            cand = np.stack([np.column_stack([SD.candidate(P, c, r) for r in CANDS]) for c in range(11)], 1)  # S x 11 x 8
            out.append(dict(name=f'{bench}/{V}', P=P, cand=cand, base=SD.readout(P)))
    return out


def raw_of(cell, choice):
    raw = cell['base'].copy()
    for c, r in enumerate(choice): raw[:, c] = cell['cand'][:, c, CANDS.index(r)]
    return raw


def fused_obj(cells, choice):
    v = []
    for cell in cells:
        P = cell['P']; X = L.r0_cols(raw_of(cell, choice), P.act, P.off); s, _, _ = L.lsml_linear(X)
        v.append(within_auc(s, P.off, P.k))
    return float(np.mean(v)), v


def main():
    t0 = time.time(); cells = load_syn(); out = {'cells': [c['name'] for c in cells]}
    # A: per channel
    A = np.array([[[within_auc(cell['cand'][:, c, i], cell['P'].off, cell['P'].k) for i in range(len(CANDS))] for c in range(11)] for cell in cells])
    oriented = np.abs(A.mean(0) - .5)                               # orientation free (L-SML sets signs)
    choiceA = [CANDS[int(np.argmax(oriented[c]))] for c in range(11)]
    out['A'] = dict(auc=A.tolist(), choice=choiceA)
    # B: coordinate descent on the fused objective
    choice = ['top10'] * 11; best, per = fused_obj(cells, choice); trace = [dict(sweep=0, obj=best, choice=list(choice))]
    print('start', round(best, 4), [round(x, 4) for x in per], flush=True)
    for sweep in range(1, 4):
        changed = False
        for c in range(11):
            for r in CANDS:
                if r == choice[c]: continue
                trial = list(choice); trial[c] = r; o, _ = fused_obj(cells, trial)
                if o > best + 1e-4: best, choice, changed = o, trial, True
        trace.append(dict(sweep=sweep, obj=best, choice=list(choice))); print('sweep', sweep, round(best, 4), choice, round(time.time() - t0), flush=True)
        if not changed: break
    out['B'] = dict(choice=choice, trace=trace, per_cell=fused_obj(cells, choice)[1])
    out['A_fused'] = fused_obj(cells, choiceA); out['top10_fused'] = fused_obj(cells, ['top10'] * 11)
    json.dump(out, open(HERE / 'WITHIN_SELECTION.json', 'w'), indent=1)
    print('A choice', choiceA, 'A fused', round(out['A_fused'][0], 4), 'top10 fused', round(out['top10_fused'][0], 4))


if __name__ == '__main__':
    main()

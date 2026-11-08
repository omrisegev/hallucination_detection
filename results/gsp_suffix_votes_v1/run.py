"""C4.U with first-flag votes on ProcessBench (Omri's idea, 2026-11-09). Design fixed before the run (this docstring).

ProcessBench, 4 PRMs, one cell = one PRM, development evidence. C4.U's arithmetic via ../gsp_gap0_v1/run.py (steps 1,
2, 4, 5 unchanged; frozen C4.U reproduced bitwise first). Only the +-1 step votes change, in EVERY column, so that all
views classify the same latent label (Jaffe 2015 assumes one shared latent class):

  base flag B_j per column (per answer): column 0 = GAP flag of the PRM answer-z; column 1 = p > .5;
  columns 2-17 = GAP flag of the oriented column (the frozen votes).
  (a) SUFFIX        from the column's first flagged step to the end of the answer: "an error has already occurred"
  (b) FIRST         only the column's first flagged step: "this is the first error"
  (c) SUFFIX+FLOOR  as (a), but a flag counts only if the step is also above an absolute floor (GAP0-median, Step 522):
                    columns 0 and 2-17 need the cell median of the global C4-oriented level (column 0: p > .5), so an
                    answer can have no flag in a column and "no error" becomes possible.
Group votes, cross-group spectral fit and posterior as in C4.U (step 6). Readout (step 8 replaced): predicted first
error = first step with posterior > .5; none -> "no error". The count is not used (with a cumulative latent its sum
counts steps after the error, not errors).
References: PRM native; GSP with the PRM's gate and count (Step 521). Paired bootstrap as in Step 521.

    python run.py      -> RESULTS.json, run.log, TABLES.md
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1]
os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
_argv = sys.argv; sys.argv = [sys.argv[0]]
_s = importlib.util.spec_from_file_location('gap0_run', WT / 'results/gsp_gap0_v1/run.py')
G0 = importlib.util.module_from_spec(_s); sys.modules['gap0_run'] = G0; _s.loader.exec_module(G0)
sys.argv = _argv
FU, PB = G0.FU, G0.PB
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
ARMS = ['SUFFIX', 'FIRST', 'SUFFIX+FLOOR']
PN = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
PAR = []


def gate(name, ok, detail=''):
    PAR.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


def per_answer(B, off, mode):
    """B: (n_steps, m) bool. SUFFIX: cumulative OR from the first True; FIRST: only the first True."""
    out = np.zeros_like(B)
    for a, b in zip(off[:-1], off[1:]):
        cum = np.maximum.accumulate(B[a:b], axis=0)
        out[a:b] = cum if mode == 'SUFFIX' else cum & ~np.vstack([np.zeros((1, B.shape[1]), bool), cum[:-1]])
    return out


def base_flags(pr, ab, A, act, floor):
    V0 = pr['V0']; p5 = np.asarray(ab[1], bool); B = V0 > 0
    B[:, 1] = p5
    if floor:
        B[:, 0] &= p5
        for j in range(2, B.shape[1]):
            B[:, j] &= act[:, j] & (A[:, j] > np.median(A[act[:, j], j]))
    return B


def first_above(off, P, t=.5):
    return PB.first_above(off, P, t)


def run(prm):
    t0 = time.time(); L = G0.load('processbench', prm); D = L['D']; c, X, ab = L['c'], L['X'], L['ab']; off = c.off
    pr = G0.prep(c, X, ab); ref = FU.c4u(c, X, ab); base = G0.finish(c, G0.group_votes(pr['V0'], pr), pr)
    gate(f'{prm} frozen C4.U reproduced bitwise', np.array_equal(base['flags'], ref['flags']) and np.array_equal(base['posterior'], ref['posterior']))
    A, act = G0.absolute_levels(L['G'], L['act3'], pr, len(X))
    P, fits = {}, {}
    for arm in ARMS:
        B = base_flags(pr, ab, A, act, floor=arm.endswith('FLOOR'))
        T = per_answer(B, off, 'FIRST' if arm == 'FIRST' else 'SUFFIX')
        r = G0.finish(c, G0.group_votes(np.where(T, 1., -1.), pr), pr)
        P[arm] = first_above(off, r['posterior'])
        k = np.add.reduceat((r['posterior'] > .5).astype(int), off[:-1])
        fits[arm] = dict(prevalence=r['prevalence'], psi=np.asarray(r['psi']).round(3).tolist(), eta=np.asarray(r['eta']).round(3).tolist(),
                         answers_no_error=float((k == 0).mean()), column_vote_rate=np.round(T.mean(0), 3).tolist())
    P['PRM native'] = PB.preds_from_flags(off, D['native'])
    P['GSP, PRM gate + count (Step 521)'] = PB.nc_preds(D, ref['rank'])[0]
    rows = {k: PB.metrics(D, v) for k, v in P.items()}
    lab = D['labels']; e = lab != -1
    place = {k: dict(early=float(100 * np.mean((v[e] < lab[e]) & (v[e] >= 0))), exact=float(100 * np.mean(v[e] == lab[e])),
                     late=float(100 * np.mean(v[e] > lab[e])), said_no_error=float(100 * np.mean(v[e] == -1))) for k, v in P.items()}
    pairs = [(a, 'PRM native') for a in ARMS] + [(a, 'GSP, PRM gate + count (Step 521)') for a in ARMS]
    B_ = PB.boot(D, PB.clusters(D['uids']), P, pairs)
    print(prm, f'{time.time() - t0:.0f}s', {k: round(v['avg_f1'], 1) for k, v in rows.items()},
          {a: round(100 * fits[a]['answers_no_error'], 1) for a in ARMS}, flush=True)
    return dict(rules=rows, placement=place, fits=fits, bootstrap=B_, true_correct_share=float((~e).mean()))


def tables(R):
    L = ['# C4.U with first-flag votes on ProcessBench (2026-11-09)', '',
         'Development evidence; ProcessBench, 4 PRMs, one PRM per cell. Design: `run.py` docstring (fixed before the run).',
         'Readout: first step with posterior > .5. F1 = harmonic mean of accuracy on erroneous and correct answers, mean of 4 subsets.', '',
         '## Average F1 (error-answer acc / correct-answer acc)', '', '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ARMS + ['PRM native', 'GSP, PRM gate + count (Step 521)']:
        L.append(f'| {k} | ' + ' | '.join(f"{R[p]['rules'][k]['avg_f1']:.1f} ({R[p]['rules'][k]['error_acc']:.0f} / {R[p]['rules'][k]['correct_acc']:.0f})"
                                         for p in PRMS) + ' |')
    L += ['', '## Where the prediction lands on erroneous answers (% early / exact / late / said "no error")', '',
          '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ARMS + ['PRM native', 'GSP, PRM gate + count (Step 521)']:
        L.append(f'| {k} | ' + ' | '.join('{early:.0f} / {exact:.0f} / {late:.0f} / {said_no_error:.0f}'.format(**R[p]['placement'][k]) for p in PRMS) + ' |')
    L += ['', '## Share of answers predicted "no error" (true: 34.7%) and estimated prevalence of the latent label', '',
          '| arm | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for a in ARMS:
        L.append(f'| {a} | ' + ' | '.join(f"{100 * R[p]['fits'][a]['answers_no_error']:.1f}% (prev {R[p]['fits'][a]['prevalence']:.3f})" for p in PRMS) + ' |')
    L += ['', '## Paired bootstrap, average F1 (1,000 draws, question-clustered, subset-stratified)', '', '| PRM | contrast | delta | 95% CI |', '|---|---|---|---|']
    for p in PRMS:
        for x in R[p]['bootstrap']:
            L.append(f"| {PN[p]} | {x['contrast']} | {x['delta']:+.1f} | [{x['ci_low']:+.1f}, {x['ci_high']:+.1f}] |")
    (HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')


def main():
    R = {p: run(p) for p in PRMS}
    (HERE / 'RESULTS.json').write_text(json.dumps({'note': 'ProcessBench, development evidence.', 'cells': R, 'parity': PAR + PB.PAR},
                                                  indent=1, default=float))
    tables(R)
    print('DONE', sum(x['ok'] for x in PAR + PB.PAR), 'of', len(PAR + PB.PAR), 'gates pass')


if __name__ == '__main__':
    main()

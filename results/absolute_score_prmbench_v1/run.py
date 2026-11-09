"""The PRM-anchored calibrated step probability of Step 526, applied to PRMBench (Omri, 2026-11-09).
Design fixed before the run (this docstring). PRMBench, 4 PRMs, one cell = one PRM. Development evidence (PRMBench
has been inspected repeatedly). A new fusion, not C4.U (frozen C4.U is untouched and only reproduced as a reference).

Model: identical to ../absolute_score_v1/run.py (same `em` function, imported, not copied):
  prior P(step erroneous) = p_i = 1 - PRM reward; telemetry x_i | y ~ N(mu_y, Sigma), shared full covariance;
  posterior q_i = sigmoid(logit p_i + w . x_i + b); EM from q = p, label-free, on ALL steps of the cell
  (94,203 steps, 6,969 answers; the official keep mask is used only to score).
Telemetry inputs: GLOBAL (16 channels, global rank->normal over the cell, standardized) and ANSWERZ (the same channels
after per-answer z = R1 columns 2-17).
Readout for PRMBench (it scores every step, not only the first error): flag step i iff q_i > .5; the within-answer
ranking score is q. With w = 0 this is the PRM's own rule (reward < .5).
Reported per cell: official PRMScore and its categories, within-AUC, TPR / FPR, mean flags per answer, answers with
no flag; references PRM native and frozen C4.U (both reproduced against c4u_external_v1/FIXED.json, else stop);
paired bootstrap (E.boot_weights, question-grouped, same draws as c4u_external_v1) of GLOBAL - PRM native,
GLOBAL - C4.U, GLOBAL - ANSWERZ, in PRMScore and within-AUC.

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
_s = importlib.util.spec_from_file_location('abs_pb', WT / 'results/absolute_score_v1/run.py')
AB = importlib.util.module_from_spec(_s); sys.modules['abs_pb'] = AB; _s.loader.exec_module(AB)
sys.argv = _argv
G0 = AB.G0; RX, FU, E = G0.RX, G0.FU, G0.E
PRMS, PN = AB.PRMS, AB.PN
ARMS = ['GLOBAL', 'ANSWERZ']
ROWS = ARMS + ['PRM native', 'C4.U (frozen)']
PAR = []


def gate(name, ok, detail=''):
    PAR.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


def run(prm):
    t0 = time.time(); key = f'prmbench|{prm}|R1'
    L = G0.load('prmbench', prm); c, X, ab, ans_eval, wk = L['c'], L['X'], L['ab'], L['ans_eval'], L['wk']
    p = 1 - c.extra['reward']; G = L['G']; Xg = (G - G.mean(0)) / G.std(0); Xz = X[:, 2:]
    meth, fits = {}, {}
    for arm, Xa in (('GLOBAL', Xg), ('ANSWERZ', Xz)):
        q, fits[arm] = AB.em(p, Xa)
        meth[arm] = dict(score=q, F=q > .5, native=False)
    meth['PRM native'] = dict(score=p, F=c.native_flag.astype(bool), native=True)
    r = FU.c4u(c, X, ab)
    meth['C4.U (frozen)'] = dict(score=r['rank'], F=r['flags'].astype(bool), native=False)
    stt = {m: RX.stats(c, ans_eval, wk, d) for m, d in meth.items()}
    res = {}
    for m, d in meth.items():
        o = RX.row_metrics(c, ans_eval, d, stt[m])
        o['cat'], _ = RX.categories(c, d['F'], stt[m][1], d['native'], key, m)
        res[m] = o
    fx = G0.FIXED[key]['methods']
    for m, ref in (('PRM native', 'PRM native'), ('C4.U (frozen)', 'C4.U')):
        for f in ('official', 'within_auc'):
            gate(f'{key} {m} {f} == FIXED.json', abs(res[m][f] - fx[ref][f]) < 1e-9, (res[m][f], fx[ref][f]))
    nflag = {m: np.add.reduceat(d['F'].astype(int), c.off[:-1]) for m, d in meth.items()}
    terr = np.add.reduceat((c.err & c.keep.astype(bool)).astype(int), c.off[:-1])
    for m in res:
        res[m]['answers_no_flag_pct'] = float(100 * np.mean(nflag[m][ans_eval] == 0))
        res[m]['answer_hit_pct'] = float(100 * np.mean(nflag[m][ans_eval & (terr > 0)] > 0))
    for a in ARMS:
        fits[a]['changed_vs_prm_pct'] = float(100 * np.mean(meth[a]['F'] != (p > .5)))
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    boots = {}
    for a, b in (('GLOBAL', 'PRM native'), ('ANSWERZ', 'PRM native'), ('GLOBAL', 'C4.U (frozen)'), ('GLOBAL', 'ANSWERZ')):
        o = RX.S8.boot(c, stt[a], stt[b], Wa)
        gate(f'{key} boot point {a} - {b}', abs(o['official']['delta'] - (res[a]['official'] - res[b]['official'])) < 1e-6)
        boots[f'{a} - {b}'] = o
    print(prm, f'{time.time() - t0:.0f}s', {m: (round(v['official'], 2), round(v['within_auc'], 3)) for m, v in res.items()},
          {a: (fits[a]['iters'], round(fits[a]['mean_q'], 3), round(fits[a]['llr_sd'], 2)) for a in ARMS}, flush=True)
    return dict(rows=res, fits=fits, bootstrap=boots, true_error_free_pct=float(100 * np.mean(terr[ans_eval] == 0)),
                true_step_error_rate=float(c.err[c.keep.astype(bool)].mean()))


def tables(R):
    L = ['# PRM-anchored calibrated step probability on PRMBench (2026-11-09)', '',
         'Development evidence; PRMBench, 4 PRMs, one PRM per cell. Design: `run.py` docstring (fixed before the run).',
         'Same model as ProcessBench Step 526 (`../absolute_score_v1`); flags = steps with q > .5. A new fusion, not C4.U.', '',
         '## Official PRMScore (within-AUC)', '', '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ROWS:
        L.append(f'| {k} | ' + ' | '.join(f"{R[p]['rows'][k]['official']:.2f} ({R[p]['rows'][k]['within_auc']:.3f})" for p in PRMS) + ' |')
    L += ['', '## Paired bootstrap (question-grouped, as c4u_external_v1): PRMScore delta [95% CI]; within-AUC delta [95% CI]', '',
          '| PRM | contrast | PRMScore | within-AUC |', '|---|---|---|---|']
    for p in PRMS:
        for k, o in R[p]['bootstrap'].items():
            a, b = o['official'], o['auc']
            L.append(f"| {PN[p]} | {k} | {a['delta']:+.2f} [{a['ci'][0]:+.2f}, {a['ci'][1]:+.2f}] | {b['delta']:+.3f} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}] |")
    L += ['', '## Flagging (official orientation, positive = VALID step: TPR = valid steps kept, FPR = erroneous steps missed; mean flags per answer; answers with no flag %; answers with an error that get >= 1 flag %)', '',
          '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ROWS:
        L.append(f'| {k} | ' + ' | '.join(f"{R[p]['rows'][k]['TPR']:.2f} / {R[p]['rows'][k]['FPR']:.2f}; {R[p]['rows'][k]['mean_flags']:.2f}; "
                                         f"{R[p]['rows'][k]['answers_no_flag_pct']:.1f}%; {R[p]['rows'][k]['answer_hit_pct']:.1f}%" for p in PRMS) + ' |')
    L.append('| truth | ' + ' | '.join(f"step error rate {R[p]['true_step_error_rate']:.3f}; error-free answers {R[p]['true_error_free_pct']:.1f}%" for p in PRMS) + ' |')
    L += ['', '## Fit (mean q vs mean PRM p; spread of the telemetry log-odds; steps whose flag differs from the PRM; EM iterations)', '',
          '| arm | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for a in ARMS:
        L.append(f'| {a} | ' + ' | '.join(f"q {R[p]['fits'][a]['mean_q']:.3f} vs p {R[p]['fits'][a]['mean_p']:.3f}; sd {R[p]['fits'][a]['llr_sd']:.2f}; "
                                         f"{R[p]['fits'][a]['changed_vs_prm_pct']:.1f}%; {R[p]['fits'][a]['iters']}{'' if R[p]['fits'][a]['converged'] else ' (not converged)'}" for p in PRMS) + ' |')
    cats = list(R[PRMS[0]]['rows']['GLOBAL']['cat'])
    L += ['', '## Official categories (PRMScore per category)', '', '| PRM | rule | ' + ' | '.join(cats) + ' |', '|---|---|' + '---|' * len(cats)]
    for p in PRMS:
        for k in ROWS:
            L.append(f'| {PN[p]} | {k} | ' + ' | '.join(f"{R[p]['rows'][k]['cat'][x]:.1f}" for x in cats) + ' |')
    (HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')


def main():
    R = {p: run(p) for p in PRMS}
    (HERE / 'RESULTS.json').write_text(json.dumps({'note': 'PRMBench, development evidence.', 'cells': R, 'parity': PAR}, indent=1, default=float))
    tables(R)
    print('DONE', sum(x['ok'] for x in PAR), 'of', len(PAR), 'gates pass')


if __name__ == '__main__':
    main()

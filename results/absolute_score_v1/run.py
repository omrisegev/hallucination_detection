"""A per-step error probability on an absolute scale, anchored on the PRM, for ProcessBench (Omri, 2026-11-09).
Design fixed before the run (this docstring). ProcessBench, 4 PRMs, one cell = one PRM. Development evidence.
This is a new fusion, not C4.U (frozen C4.U is untouched).

Model (label-free, fitted by EM on the cell's steps):
  latent y_i in {0, 1} (step i erroneous);  prior P(y_i = 1) = p_i, the PRM's own error probability 1 - reward;
  telemetry x_i | y ~ N(mu_y, Sigma), one covariance shared by both classes (full, so the 16 channels may depend on each
  other within a class), telemetry independent of the PRM given y.
  Posterior  q_i = sigmoid( logit(p_i) + w . x_i + b ),  w = Sigma^-1 (mu_1 - mu_0)  (linear discriminant).
  EM: start from responsibilities = p; M-step: weighted means and pooled covariance (+1e-6 ridge); E-step: q; stop
  when max |q change| < 1e-6 or after 500 iterations. With the PRM prior fixed per step, EM maximizes the likelihood
  of the telemetry under the mixture; nothing is tuned on labels.
  The telemetry adds evidence to the PRM in logit space. With no telemetry evidence (w = 0) q = p, so the PRM's own
  rule (p > .5) is the special case.
Telemetry inputs (the contrast Omri asked about):
  GLOBAL  the 16 channels as global rank->normal values over the cell, standardized (no per-answer normalization)
  ANSWERZ the same 16 channels after per-answer z (R1 columns 2-17)
Readout: predicted first error = first step with q > .5; none -> "no error".
Reported: F1 (mean of 4 subset F1s), accuracy on erroneous / correct answers, landing (early / exact / late), share
"no error" (true 34.7%), mean q (model prevalence), the weights, paired bootstrap vs the PRM native rule.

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
PB, AR = G0.PB, G0.AR
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
PN = {'qwen_prm_7b': 'Qwen-7B', 'qwen_prm_72b': 'Qwen-72B', 'pure_prm': 'PURE', 'rlhflow_prm': 'RLHFlow'}
ARMS = ['GLOBAL', 'ANSWERZ']


def logit(p):
    return np.log(p / (1 - p))


def em(p, X, iters=500, tol=1e-6):
    p = np.clip(p, 1e-4, 1 - 1e-4); lp = logit(p); q = p.copy(); n, d = X.shape
    for it in range(iters):
        w1, w0 = q.sum(), (1 - q).sum()
        m1 = (q[:, None] * X).sum(0) / w1; m0 = ((1 - q)[:, None] * X).sum(0) / w0
        D1, D0 = X - m1, X - m0
        S = ((q[:, None] * D1).T @ D1 + ((1 - q)[:, None] * D0).T @ D0) / n + 1e-6 * np.eye(d)
        Si = np.linalg.inv(S); w = Si @ (m1 - m0); b = -.5 * (m1 @ Si @ m1 - m0 @ Si @ m0)
        qn = 1 / (1 + np.exp(-(lp + X @ w + b)))
        dq = np.abs(qn - q).max(); q = qn
        if dq < tol:
            break
    return q, dict(iters=it + 1, converged=bool(dq < tol), w=w.round(4).tolist(), b=float(b), mean_q=float(q.mean()),
                   mean_p=float(p.mean()), llr_sd=float((X @ w + b).std()))


def run(prm):
    t0 = time.time(); L = G0.load('processbench', prm); D = L['D']; off = D['off']; p = 1 - D['r']
    G = L['G']; Xg = (G - G.mean(0)) / G.std(0); Xz = L['X'][:, 2:]
    P, fits = {}, {}
    for arm, X in (('GLOBAL', Xg), ('ANSWERZ', Xz)):
        q, fits[arm] = em(p, X)
        P[arm] = PB.first_above(off, q, .5)
        fits[arm]['answers_no_error'] = float(np.mean(P[arm] == -1))
    P['PRM native'] = PB.preds_from_flags(off, D['native'])
    rows = {k: PB.metrics(D, v) for k, v in P.items()}
    lab = D['labels']; e = lab != -1
    place = {k: dict(early=float(100 * np.mean((v[e] < lab[e]) & (v[e] >= 0))), exact=float(100 * np.mean(v[e] == lab[e])),
                     late=float(100 * np.mean(v[e] > lab[e])), said_no_error=float(100 * np.mean(v[e] == -1))) for k, v in P.items()}
    B = PB.boot(D, PB.clusters(D['uids']), P, [(a, 'PRM native') for a in ARMS] + [('GLOBAL', 'ANSWERZ')])
    print(prm, f'{time.time() - t0:.0f}s', {k: round(v['avg_f1'], 1) for k, v in rows.items()},
          {a: (fits[a]['iters'], round(fits[a]['mean_q'], 3), round(100 * fits[a]['answers_no_error'], 1)) for a in ARMS}, flush=True)
    return dict(rules=rows, placement=place, fits=fits, bootstrap=B, names=AR.N16)


def tables(R):
    L = ['# PRM-anchored calibrated step probability on ProcessBench (2026-11-09)', '',
         'Development evidence; ProcessBench, 4 PRMs. Design: `run.py` docstring, fixed before the run. A new fusion, not C4.U.', '',
         '## Average F1 (error-answer acc / correct-answer acc)', '', '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ARMS + ['PRM native']:
        L.append(f'| {k} | ' + ' | '.join(f"{R[p]['rules'][k]['avg_f1']:.1f} ({R[p]['rules'][k]['error_acc']:.0f} / {R[p]['rules'][k]['correct_acc']:.0f})" for p in PRMS) + ' |')
    L += ['', '## Landing on erroneous answers (% early / exact / late / said "no error")', '', '| rule | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for k in ARMS + ['PRM native']:
        L.append(f'| {k} | ' + ' | '.join('{early:.0f} / {exact:.0f} / {late:.0f} / {said_no_error:.0f}'.format(**R[p]['placement'][k]) for p in PRMS) + ' |')
    L += ['', '## Fit (share "no error", true 34.7%; mean q vs mean PRM p; spread of the telemetry log-odds; EM iterations)', '',
          '| arm | ' + ' | '.join(PN[p] for p in PRMS) + ' |', '|---|' + '---|' * 4]
    for a in ARMS:
        L.append(f'| {a} | ' + ' | '.join(f"{100 * R[p]['fits'][a]['answers_no_error']:.1f}%; q {R[p]['fits'][a]['mean_q']:.3f} vs p {R[p]['fits'][a]['mean_p']:.3f}; "
                                         f"sd {R[p]['fits'][a]['llr_sd']:.2f}; {R[p]['fits'][a]['iters']}{'' if R[p]['fits'][a]['converged'] else ' (not converged)'}" for p in PRMS) + ' |')
    L += ['', '## Paired bootstrap, average F1 (1,000 draws, question-clustered, subset-stratified)', '', '| PRM | contrast | delta | 95% CI |', '|---|---|---|---|']
    for p in PRMS:
        for x in R[p]['bootstrap']:
            L.append(f"| {PN[p]} | {x['contrast']} | {x['delta']:+.1f} | [{x['ci_low']:+.1f}, {x['ci_high']:+.1f}] |")
    (HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')


def main():
    R = {p: run(p) for p in PRMS}
    (HERE / 'RESULTS.json').write_text(json.dumps({'note': 'ProcessBench, development evidence.', 'cells': R}, indent=1, default=float))
    tables(R)
    print('DONE')


if __name__ == '__main__':
    main()

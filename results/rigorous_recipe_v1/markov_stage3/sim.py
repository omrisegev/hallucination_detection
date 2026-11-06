"""Stage 3.1 simulation (extends theory_audit agentB/sim.py): a known 2-state chain, continuous channels, votes by an
absolute threshold (no artifact) or by GAP on per-answer z (the recipe's votes). Does the within-answer permutation
null remove the GAP/z artifact from the lag moments, and does lambda -> (a, b) come back?
Estimators (all label-free, all with u, pi, delta, eta from the spectral fit on the votes, as in the carries):
  plain      rho_1 = <C_1, u u^T> / |u|^4            (all entries)
  plain_od   same, off-diagonal entries only
  corrected  solve lam - mbar_1(lam) = rho_1 - rho_1^perm
  EM         label-free EM of (pi1, a, b) with the spectral emissions (Step 494's estimator), as context
Variants: STAT (stationary start), START (pi_1 = .05, errors rarely at step 1), HET (answer-level heterogeneity of b,
not a chain effect: b_a = b * Gamma(2)/2).  python sim.py -> SIM.json, sim.log
"""
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import markov as MK  # noqa: E402
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import spectral_binary  # noqa: E402
_s = importlib.util.spec_from_file_location('hmm494', HERE.parents[1] / 'hmm_fill_v1/hmm.py')
H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
S8 = C.S8
MU = np.array([1.2, 1.0, .8, 1.0, .6, 1.4])
REGIMES = {'PRMBench-like': (.42, .12), 'Socratic-like': (.63, .25)}


def simulate(rng, a, b, variant, nA=4000, nmean=10):
    n = np.maximum(2, rng.poisson(nmean, nA)); off = np.r_[0, np.cumsum(n)]; y = np.zeros(off[-1], bool)
    pinf = b / (1 - (a - b))
    for j in range(nA):
        bj = b * rng.gamma(2.) / 2 if variant == 'HET' else b
        aj = min(bj + (a - b), .999)
        y[off[j]] = rng.random() < (.05 if variant == 'START' else pinf)
        for t in range(off[j] + 1, off[j + 1]):
            y[t] = rng.random() < (aj if y[t - 1] else bj)
    X = y[:, None] * MU + rng.normal(size=(len(y), len(MU)))
    return y, off, n, X


def estimate(V, off, n, run_em):
    sp = spectral_binary(V, 0); x = V - V.mean(0); u = sp['u']
    pibar = float(np.clip(sp['prevalence'], .01, .99))
    r1, r2 = MK.rho(x, off, u, 1), MK.rho(x, off, u, 2)
    r1o = MK.rho(x, off, u, 1, offdiag=True)
    p1, p2 = MK.rho(x, off, u, 1, perm=True), MK.rho(x, off, u, 2, perm=True)
    lc, clip = MK.corrected_lambda(r1 - p1, n)
    pi1 = MK.first_step_prevalence(V, off, sp['delta'], sp['eta'])
    out = dict(pibar=pibar, pi1=pi1, rho1=r1, rho2=r2, rho1_perm=p1, rho2_perm=p2,
               valid_plain=r2 - r1 * r1, valid_corr=(r2 - p2) - MK.predicted_corrected(lc, n, 2))
    for nm, lam in (('plain', r1), ('plain_od', r1o), ('corrected', lc)):
        aa, bb, _, cl = MK.chain_from_moments(lam, pibar, pi1, n)
        out[nm] = dict(lam=lam, a=aa, b=bb, clipped=cl or (nm == 'corrected' and clip))
    if run_em:
        le1, le0 = H.log_emissions(V, sp['psi'], sp['eta'])
        _, d = H.em(le1, le0, off, start=pibar)
        out['EM'] = dict(lam=d['a'] - d['b'], a=d['a'], b=d['b'], pi1=d['pi'])
    return out


def main(reps=8):
    rng = np.random.default_rng(20261106); res = {}
    for reg, (a, b) in REGIMES.items():
        for variant in ('STAT', 'START', 'HET'):
            for scheme in ('ABS', 'GAP'):
                rows = []
                for r in range(reps):
                    y, off, n, X = simulate(rng, a, b, variant)
                    if scheme == 'ABS':
                        V = np.where(X > MU / 2, 1., -1.)
                    else:
                        cc = SimpleNamespace(off=off)
                        V = np.column_stack([np.where(S8.gap_flags(cc, X[:, k]), 1., -1.) for k in range(X.shape[1])])
                    e = estimate(V, off, n, run_em=(r < 4))
                    pos = np.arange(len(y)) - np.repeat(off[:-1], n)
                    e['true'] = dict(lam_emp=float(np.corrcoef(y[pos < np.repeat(n, n) - 1], y[np.flatnonzero(pos < np.repeat(n, n) - 1) + 1])[0, 1]),
                                     pi=float(y.mean()), pi1=float(y[off[:-1]].mean()), vote_rate=float((V > 0).mean()))
                    rows.append(e)
                key = f'{reg}|{variant}|{scheme}'; res[key] = dict(true_a=a, true_b=b, true_lam=a - b, rows=rows)
                summ = {nm: (np.mean([r_[nm]['a'] for r_ in rows if nm in r_]), np.mean([r_[nm]['b'] for r_ in rows if nm in r_]),
                             np.mean([r_[nm]['lam'] for r_ in rows if nm in r_]), np.std([r_[nm]['lam'] for r_ in rows if nm in r_]))
                        for nm in ('plain', 'plain_od', 'corrected', 'EM')}
                res[key]['summary'] = {k: dict(a=v[0], b=v[1], lam=v[2], lam_sd=v[3]) for k, v in summ.items()}
                print(f"{key:30s} true a {a} b {b} lam {a - b:.2f} | pibar {np.mean([r_['pibar'] for r_ in rows]):.3f} (true {np.mean([r_['true']['pi'] for r_ in rows]):.3f})"
                      f" pi1 {np.mean([r_['pi1'] for r_ in rows]):.3f} (true {np.mean([r_['true']['pi1'] for r_ in rows]):.3f})", flush=True)
                for nm, (ma, mb, ml, sl) in summ.items():
                    print(f"      {nm:9s} lam {ml:+.3f} (sd {sl:.3f})  a {ma:.3f}  b {mb:.3f}", flush=True)
                print(f"      validity plain {np.mean([r_['valid_plain'] for r_ in rows]):+.4f}  corrected {np.mean([r_['valid_corr'] for r_ in rows]):+.4f}"
                      f"  rho1_perm {np.mean([r_['rho1_perm'] for r_ in rows]):+.3f}", flush=True)
    (HERE / 'SIM.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

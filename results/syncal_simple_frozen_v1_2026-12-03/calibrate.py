"""Recomputes the two thresholds of SynCal-corrected-simple-v1 from the synthetic prefix pairs only (no labels).

Pairs: the dev synthetic pairs of SynCal (V3: the last number of step k changed by +-1; V4: step k replaced by another
answer's step to the same question). Pseudo-clean = parent steps 0..k, pseudo-wrong = child steps 0..k.
tau = (1-beta) quantile of the reference scores, beta in 0..1 by .01; the beta with the largest pseudo-metric wins,
ties go to the larger beta (SynCal's own rule).
  ProcessBench: reference = all pseudo-clean step scores; pseudo-metric = ProcessBench average F1 of the first flag.
  PRMBench:     reference = pseudo-clean step scores that GAP selects; pseudo-metric = PRMScore, error at step k.
Writes CALIBRATION.json and asserts that the recomputed taus equal simple.TAU to 1e-12.
Depends on untracked code (phase1.py of ssl_synthetic_readout_dev_v1_2026-11-27 and the replay snapshot); the frozen
recipe itself (simple.py) does not.

Run:  .venv/bin/python -B results/syncal_simple_frozen_v1_2026-12-03/calibrate.py
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import audit  # noqa: E402

audit.install()
import numpy as np  # noqa: E402

import simple as S  # noqa: E402

PHASE1 = ROOT / 'results/ssl_synthetic_readout_dev_v1_2026-11-27/phase1.py'
BETAS = np.round(np.arange(0, 1.0001, .01), 2)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pseudo_metric(P1, bench, flags, off, kerr, sub):
    if bench == 'processbench':
        return P1.L.pb_metrics(P1.L.pb_predict(flags, off), kerr, sub)['average F1']
    err = np.zeros(off[-1], bool)
    w = kerr >= 0
    err[off[:-1][w] + kerr[w]] = True
    return P1.L.prmscore(err, flags, np.ones(off[-1], bool), off)


def main():
    S.check_cgcp()
    P1 = load('phase1', PHASE1)
    out = dict(recipe_id=S.RECIPE_ID, betas=BETAS.tolist(), benchmarks={})
    for bench in S.BENCHES:
        params = S.load_params(bench)
        z = P1.features(bench)
        c = P1.pool_original(bench, z)
        pc, pw, meta, _ = P1.pair_pools(bench, c, z)
        rp = np.vstack([P1.readout(pc, 'top10', prefix=True), P1.readout(pw, 'top10', prefix=True)])
        ap = np.vstack([pc.act, pw.act]).astype(bool)
        offp, n = meta['off'], meta['n_pairs']
        g = S.score_g(rp, ap, offp, params)
        gp = S.gap(rp, ap, offp, params)
        clean = np.zeros(offp[-1], bool)
        clean[:offp[n]] = True
        ref = g[clean] if bench == 'processbench' else g[clean & gp]
        curve = []
        for b in BETAS:
            t = -np.inf if b >= 1 else (ref.max() if b <= 0 else np.quantile(ref, 1 - b))
            curve.append(pseudo_metric(P1, bench, S.rule(bench, g, gp, t), offp, meta['kerr'], meta['sub']))
        curve = np.array(curve)
        best = float(BETAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max())
        tau = -np.inf if best >= 1 else (float(ref.max()) if best <= 0 else float(np.quantile(ref, 1 - best)))
        assert abs(tau - S.TAU[bench]) < 1e-12, (bench, tau, S.TAU[bench])
        out['benchmarks'][bench] = dict(n_pairs=int(n), n_reference_steps=int(len(ref)), beta=best, tau=tau,
                                        pseudo_metric_max=float(curve.max()), curve=[float(x) for x in curve])
        print(bench, dict(n_pairs=int(n), beta=best, tau=tau, pseudo_max=round(float(curve.max()), 2)), flush=True)
    rec = audit.report(ROOT)
    assert not rec['label_files_opened'] and not rec['label_keys_read'], rec
    out['labels_read'] = False
    out['audit'] = rec
    (HERE / 'CALIBRATION.json').write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
    print('CALIBRATION.json written; both taus equal simple.TAU')
    return 0


if __name__ == '__main__':
    sys.exit(main())

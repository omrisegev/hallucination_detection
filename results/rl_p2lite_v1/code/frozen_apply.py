"""P2-lite (recipe GRPO-maskfb-syncal-simple-frozen-v1, Omri approved 2026-12-06 20:31 UTC): apply the FROZEN Stage-A
B-self parameters of SynCal-corrected-simple-v1 (PARAMS_vppo_self.npz + TAU of RUN_vppo_self.json, fitted once on the
starting policy's own Stage-A rollouts, no label) to a new STEPS table. Nothing is refitted.
Flags = every step with GAP and G > TAU (run_any.py stage5 'every_wrong'); step indices are ORIGINAL 0-based indices
(ProcessBench-type pool drops empty steps).
python frozen_apply.py --recipe-dir CGCP_DIR --params PARAMS.npz --tau TAU --steps STEPS.npz --out FLAGS.json
          [--gate-tol 2e-6]"""
import argparse, json, os, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import numpy as np


def load_steps(path, gate_tol):
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z['info']))
        g = info['gate']
        ok = g['status'] == 'PASS' or (g.get('answers', 0) > 0 and g['max_abs_diff_all'] <= gate_tol)
        assert ok, ('extract gate failed', g)
        return dict(uids=z['uids'].astype(str), offsets=z['offsets'].astype(np.int64), nonempty=z['nonempty'].astype(bool),
                    stats=z['stats'], step5=z['step5'], digit_active=z['digit_active']), g


def apply(F, f, params, tau):
    c = F.pool('processbench', f['offsets'], f['nonempty'], f['stats'], f['step5'], f['digit_active'])
    raw, act, off = F.readout(c), c['act'], c['off']
    g = F.rankgauss(F.center_trio(raw, off, params['table']), act, params['refs_corrected']) @ params['weights_corrected']
    gap = F.gap_flags(F.r0_cols(raw, act, off) @ params['weights1'], off)
    every = gap & (g > tau)
    out = {}
    for j, u in enumerate(f['uids']):
        a, b = off[j], off[j + 1]
        oi = c['original_index'][a:b]
        out[str(u)] = dict(n_steps_total=int(f['offsets'][j + 1] - f['offsets'][j]), kept=[int(x) for x in oi],
                           flagged=[int(x) for x in oi[every[a:b]]], G=[float(x) for x in g[a:b]],
                           gap=[bool(x) for x in gap[a:b]])
    return out, every


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recipe-dir', required=True); ap.add_argument('--params', required=True)
    ap.add_argument('--tau', type=float, required=True); ap.add_argument('--steps', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--gate-tol', type=float, default=2e-6)
    a = ap.parse_args()
    sys.path.insert(0, a.recipe_dir)
    import recipe as F
    params = F.load_params(a.params)
    f, gate = load_steps(a.steps, a.gate_tol)
    out, every = apply(F, f, params, a.tau)
    rec = dict(recipe='SynCal-corrected-simple-v1 frozen B-self params', tau=a.tau, gate=gate, n_answers=len(out),
               n_flagged_steps=int(every.sum()), answers=out)
    tmp = a.out + '.tmp'
    json.dump(rec, open(tmp, 'w')); os.replace(tmp, a.out)
    print('FROZEN_APPLY', len(out), 'answers', int(every.sum()), 'flagged steps', 'gate', gate.get('max_abs_diff_all'))


if __name__ == '__main__':
    main()

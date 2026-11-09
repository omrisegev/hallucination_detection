"""Stage B: label-free diagnostics (PROTOCOL.md section 4). Reads no labels and no scores.

    python stage0.py            -> RESULTS_stage0.json, stage0.log ; also caches s, g per cell in cache/
"""
import json
import time

import numpy as np

import cells as CL
import estimators as ES

HERE = CL.HERE
CACHE = HERE / 'cache'; CACHE.mkdir(exist_ok=True)
B_DRAWS, SEED = 200, 0


def run_cell(bench, prm):
    t0 = time.time(); C = CL.load(bench, prm)
    off, p, V, X, groups, ev = C['off'], C['p'], C['V'], C['X'], C['groups'], C['ev']
    native = ev['D']['native'] if bench == 'processbench' else np.asarray(ev['c'].native_flag, bool)
    out = dict(n_answers=int(len(off) - 1), n_steps=int(off[-1]), r_V=float(V.mean()),
               vote_equals_native_share=float(np.mean(V == native)))
    fold = ES.group_folds(groups, 5, SEED)
    try:
        s, info = ES.student_oof(X, p, fold, off)
    except ES.Failure as e:
        out.update(status='FAIL', reason=f'student: {e}'); print(bench, prm, out['reason'], flush=True); return out
    out['student_folds'] = info
    g = ES.isotonic_oof(s, V, fold, off); h = ES.strata_position(off)
    np.savez_compressed(CACHE / f'{bench}__{prm}.npz', s=s, g=g, fold=fold, h=h)
    d = ES.diagnose(off, p, s, g, h, groups, B_DRAWS, SEED)
    d['HW']['b_h'] = [float(v) for v in d['HW']['b_h']]
    out.update(d); out['seconds'] = time.time() - t0
    hw, cf, an = d['HW'], d['CONF'], d['ANCHOR']
    print(f"{bench:12s} {prm:13s} {d['status']}  r_V {d['r_V']:.3f} | HW psi {hw['psi']:.3f} eta {hw['eta']:.3f} b {hw['b']:.3f} "
          f"[{d['HW_boot']['b']['lo']:.3f}, {d['HW_boot']['b']['hi']:.3f}] resid {hw['max_abs_resid']:.4f} | "
          f"CONF psi {cf['psi']:.3f} eta {cf['eta']:.3f} b {cf['b']:.3f} | ANCHOR [{an['lo']:.3f}, {an['hi']:.3f}] | "
          f"fails {[k.split()[0] for k, v in d['rules'].items() if not v]}  {out['seconds']:.0f}s", flush=True)
    return out


def main():
    R = {'note': 'Stage B, label-free diagnostics: uses no labels or scores (the loaders hold them in memory; REVIEW_2).', 'cells': {}}
    for b in CL.BENCHES:
        for p in CL.PRMS:
            R['cells'][f'{b}|{p}'] = run_cell(b, p)
    (HERE / 'RESULTS_stage0.json').write_text(json.dumps(R, indent=1, default=float))
    print('DONE', sum(v['status'] == 'PASS' for v in R['cells'].values()), 'of', len(R['cells']), 'cells pass')


if __name__ == '__main__':
    main()

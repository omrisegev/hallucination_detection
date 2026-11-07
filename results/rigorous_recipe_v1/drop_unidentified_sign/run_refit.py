"""C4.U-D2 (README.md, amendment): run.py with the sign test replaced by sign agreement under B_IN2 answer-level
resamples WITH the L-SML score s refit on each. Everything else is run.py unchanged.
python run_refit.py [--B 1000] [--workers 14]  -> cells_refit/*.npz, RESULTS_refit.json
python run_refit.py --cell socratic qwen_prm_7b R0 --B 3 --workers 1   (smoke; writes nothing)
"""
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location('dus_run', HERE / 'run.py')
R = importlib.util.module_from_spec(_s); sys.modules['dus_run'] = R; _s.loader.exec_module(R)

B_IN2, SEED_IN2, AGREE_MIN = 50, 0, .95


def sign_unstable_refit(X, s, off, cols):
    """True for each column in `cols` whose sign of corr(x_j, s_b) agrees with sign corr(x_j, s) in fewer than 95%
    of B_IN2 answer-level resamples, s_b = L-SML score refit on the resample."""
    A = len(off) - 1
    ref = np.sign([np.corrcoef(X[:, j], s)[0, 1] for j in cols])
    rng = np.random.default_rng(SEED_IN2); agree = np.zeros(len(cols))
    for _ in range(B_IN2):
        idx, _, _ = R.RB.resample_index(off, rng.multinomial(A, np.full(A, 1. / A)))
        Xb = X[idx]; sb, _, _ = R.C.lsml(Xb, Xb[:, 0])
        agree += np.sign([np.corrcoef(Xb[:, j], sb)[0, 1] for j in cols]) == ref
    return agree / B_IN2 < AGREE_MIN


R.sign_unidentified = sign_unstable_refit           # the only change (fit_two looks the name up at call time)

CHUNKS = HERE / 'chunks_refit'


def task_cached(args):
    """R.task with an on-disk cache per (cell, row chunk), so an interrupted run resumes (infrastructure only)."""
    import pickle
    bench, prm, rep, rows = args
    f = CHUNKS / f'{bench}__{prm}__{rep}__{rows[0]:04d}_{rows[-1]:04d}.pkl'
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = R.task(args)
    if len(rows) > 4:
        CHUNKS.mkdir(exist_ok=True); tmp = f.with_suffix('.tmp'); tmp.write_bytes(pickle.dumps(out))
        try:
            tmp.replace(f)
        except OSError:                                                # seen once on this machine: fall back
            f.write_bytes(tmp.read_bytes())
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=1000); ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--chunks', type=int, default=8); ap.add_argument('--cell', nargs=3)
    a = ap.parse_args()
    cells = [tuple(a.cell)] if a.cell else R.RB.CELLS
    rows = np.arange(a.B + 1); parts = np.array_split(rows, a.chunks if a.B >= a.chunks else 1)
    tasks = [(b, p, r, part.tolist()) for b, p, r in cells for part in parts]
    t0 = time.time(); got = {}
    results = map(task_cached, tasks) if a.workers == 1 else ProcessPoolExecutor(a.workers).map(task_cached, tasks)
    for key, res in results:
        got.setdefault(key, []).append(res)
        print(f'{key} rows {res["rows"][0]}-{res["rows"][-1]} {res["sec"]:.0f}s', flush=True)
    names = R.column_names(); cellres = {}
    for key, ps in got.items():
        ps.sort(key=lambda q: q['rows'][0])
        Rr = {k: np.concatenate([q[k] for q in ps]) for k in ('rows', 'auc', 'prm', 'drop', 'g', 'fail', 'K', 'prev', 'hist_prm', 'hist_auc')}
        Rr['label_within_auc_dropped'] = next(q['label_within_auc_dropped'] for q in ps if 0 in q['rows'])
        assert np.array_equal(Rr['rows'], rows)
        cellres[key] = Rr
    S = R.summarize(cellres, names)
    for key, o in S.items():
        c = o['contrasts']['C4.U-D - C4.U']['prm']
        print(key, 'dropped', o['dropped_full'], 'K', o['K_full'], 'D2-U', f"{c['point']:+.2f}", np.round(c['refit_ci'], 2),
              'collapse', o['collapse_share'], 'fail', o['fail_share'], flush=True)
    if a.cell:
        print('smoke OK (nothing written)', f'{time.time() - t0:.0f}s'); return
    D = R.decide(S)
    print('DECISION', json.dumps(D), flush=True)
    (HERE / 'cells_refit').mkdir(exist_ok=True)
    for key, Rr in cellres.items():
        np.savez_compressed(HERE / 'cells_refit' / (key.replace('|', '__') + '.npz'), arms=np.array(['C4.U', 'C4.U-D2']),
                            hist=np.array(R.HIST), names=np.array(names), **Rr)
    (HERE / 'RESULTS_refit.json').write_text(json.dumps(dict(summary=S, decision=D, B_in=B_IN2, seed_in=SEED_IN2,
                                                             agree_min=AGREE_MIN, note="arm 'C4.U-D' here = C4.U-D2",
                                                             sec=time.time() - t0), indent=1, default=float))
    print(f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

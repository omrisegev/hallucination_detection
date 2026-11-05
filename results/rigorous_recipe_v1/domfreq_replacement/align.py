"""python align.py -> ALIGN.json. Maps THREE_<bench>_<prm>.npz rows onto C10's step rows (W.load) and checks that the
rebuilt dominant_freq16 equals C10 column 11 (label-free; no labels read)."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
_s = importlib.util.spec_from_file_location('rr_c10_run', HERE.parent / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(_s); sys.modules['rr_c10_run'] = R10; _s.loader.exec_module(R10)
W, E, M = R10.W, C.E, C.M
FEATS = ('JS_flat16', 'JS_sent32', 'SUR_sent8')


def mapped(bench, prm):
    """Return (c, X, ab, wk, ans_eval, F) where F[name] is the risk-oriented, per-answer-z feature on C10's rows
    (NaN where no kept step), plus 'dom' = per-answer-z of the rebuilt dominant_freq16."""
    c, ans_eval, X, ab, wk = W.load(bench, prm, 'R0')
    T = np.load(HERE / 'inputs_three' / f'THREE_{bench}_{prm}.npz')
    ids = [str(u) for u in T['ids']]; cids = [str(u) for u in c.ids]
    pos = {u: j for j, u in enumerate(ids)}
    toff, kidx = T['offsets'].astype(np.int64), T['keep_index'].astype(np.int64)
    rows = np.full(len(kidx), -1, np.int64)
    miss = 0
    for a, u in enumerate(cids):
        if u not in pos:
            key = u.split(':')[-1] if u.split(':')[-1] in pos else None
            if key is None:
                miss += 1; continue
            u = key
        j = pos[u]
        n = toff[j + 1] - toff[j]
        # PRMBench: C10 rows are ALL steps (keep mask) -> original step index; Socratic: C10 rows are the kept
        # steps only (empty steps live in c.empty) -> position among kept steps.
        loc = kidx[toff[j]:toff[j + 1]] if bench == 'prmbench' else np.arange(n)
        assert bench == 'prmbench' or n == c.off[a + 1] - c.off[a]
        rows[toff[j]:toff[j + 1]] = c.off[a] + loc
    assert miss == 0, f'{bench} {prm}: {miss} answers missing'
    assert rows.min() >= 0 and rows.max() < c.off[-1] and len(np.unique(rows)) == len(rows)
    F = {}
    for k in FEATS + ('dominant_freq16_rebuilt',):
        v = np.full(c.off[-1], np.nan)
        v[rows] = (-T[k].astype(float)) if k in FEATS else T[k].astype(float)
        F[k] = v
    return c, X, ab, wk, ans_eval, F, rows


def answer_z_nan(v, off):
    out = np.zeros(len(v))
    for a, b in zip(off[:-1], off[1:]):
        x = v[a:b]; m = np.isfinite(x)
        if m.sum() == 0: continue
        mu, sd = x[m].mean(), max(x[m].std(), 1e-8)
        out[a:b] = np.where(m, (x - mu) / sd, 0.)
    return out


def main():
    res = {}
    for bench in ('prmbench', 'socratic'):
        for prm in M.PRMS:
            c, X, ab, wk, ans_eval, F, rows = mapped(bench, prm)
            dz = answer_z_nan(F['dominant_freq16_rebuilt'], c.off)
            col = X[:, 11]
            cov = len(rows) / c.off[-1]
            r = float(np.corrcoef(dz[rows], col[rows])[0, 1])
            mad = float(np.abs(dz[rows] - col[rows]).max())
            rr = {k: float(np.corrcoef(answer_z_nan(F[k], c.off)[rows], col[rows])[0, 1]) for k in FEATS}
            res[f'{bench}|{prm}'] = dict(steps_c10=int(c.off[-1]), steps_three=int(len(rows)), coverage=cov,
                                         dom_rebuilt_vs_col11_corr=r, dom_rebuilt_vs_col11_maxabs=mad,
                                         corr_with_col11=rr)
            print(bench, prm, res[f'{bench}|{prm}'], flush=True)
    (HERE / 'ALIGN.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

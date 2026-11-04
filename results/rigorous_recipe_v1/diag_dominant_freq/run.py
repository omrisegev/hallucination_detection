"""Diagnostic (Step 505): C10 with and without the dominant_freq16 column (col 11). Not a candidate arm:
removing a hand-picked channel is prior knowledge. python run.py -> RESULTS.json"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
spec = importlib.util.spec_from_file_location('rr_c10_run', HERE.parent / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(spec); sys.modules['rr_c10_run'] = R10; spec.loader.exec_module(R10)
W, E, S8, M = R10.W, C.E, C.S8, C.M
COL = 11
res = {}
for bench, rep in (('prmbench', 'R1'), ('socratic', 'R0')):
    for prm in M.PRMS:
        c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
        def st(score, F):
            wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
            return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
        full = R10.method_c10(c, X, ab)
        keep_cols = [j for j in range(X.shape[1]) if j != COL]
        drop = R10.method_c10(c, X[:, keep_cols], ab)
        sf, sd = st(full['rank'], full['F0']), st(drop['rank'], drop['F0'])
        Wb, inv, _ = E.boot_weights(c)
        out = dict(full=S8.point(c, sf), drop=S8.point(c, sd), drop_minus_full=S8.boot(c, sd, sf, Wb[:, inv])['official'],
                   prev_full=full['prev'], prev_drop=drop['prev'], K_full=full['K'], K_drop=drop['K'],
                   changed_flags=int((full['F0'] != drop['F0']).sum()))
        res[f'{bench}|{prm}|{rep}'] = out
        print(bench, prm, rep, f"full {out['full']['gap_prmscore']:.2f}/{out['full']['within_auc']:.3f} drop {out['drop']['gap_prmscore']:.2f}/{out['drop']['within_auc']:.3f}"
              f" diff {out['drop_minus_full']['delta']:+.2f}{np.round(out['drop_minus_full']['ci'], 2)} prev {out['prev_full']:.3f}->{out['prev_drop']:.3f} K {out['K_full']}->{out['K_drop']}", flush=True)
(HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))

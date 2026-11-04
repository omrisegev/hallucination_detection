"""Where do C6 (eigenvector-weighted) and C4 (majority) group votes differ, and are those steps majority ties?
python tie_diag.py -> tie_diag.json"""
import json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402
import importlib.util
spec = importlib.util.spec_from_file_location('wg_run', HERE / 'run.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
out = {}
for bench, rep in (('prmbench', 'R1'), ('socratic', 'R0')):
    for prm in C.M.PRMS:
        c, ans_eval, X, ab, wk = R.load(bench, prm, rep)
        s, g, _ = C.lsml(X, X[:, 0]); V = C.votes(SimpleNamespace(c=c), X, s, ab); err = c.err.astype(bool)
        rows = []
        for k in np.unique(g[g >= 0]):
            idx = np.flatnonzero(g == k); Vk = V[:, idx]
            if len(idx) < 3:
                continue
            u = rank_one_offdiag(np.cov(Vk.T), anchor=0); u = u / u.mean()
            maj = Vk.mean(1) > 0; eig = Vk @ u > 0; tie = Vk.mean(1) == 0; diff = maj != eig
            rows.append(dict(group=int(k), size=int(len(idx)), cos_to_equal=float(u.sum() / np.sqrt(len(u) * (u @ u))),
                             frac_steps_vote_changed=float(diff.mean()), frac_changed_that_were_ties=float(tie[diff].mean()) if diff.any() else None,
                             tie_rate=float(tie.mean()), label_err_rate_on_changed=float(err[diff].mean()) if diff.any() else None,
                             maj_yes_rate=float(maj.mean()), eig_yes_rate=float(eig.mean())))
        out[f'{bench}|{prm}'] = rows
        print(bench, prm, [(r['size'], round(r['cos_to_equal'], 3), round(r['frac_steps_vote_changed'], 3), r['frac_changed_that_were_ties'] and round(r['frac_changed_that_were_ties'], 2),
                            round(r['maj_yes_rate'], 3), round(r['eig_yes_rate'], 3)) for r in rows], flush=True)
(HERE / 'tie_diag.json').write_text(json.dumps(out, indent=1))

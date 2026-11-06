"""Labelled diagnostic (never selects anything): are the benchmark's own step labels a stationary 2-state chain?
Applies the same moment estimators to the true error indicators (u = 1). Labels are identical across PRMs.
python label_chain_check.py -> LABEL_CHAIN.json"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import markov as MK  # noqa: E402
import rr_common as C  # noqa: E402
out = {}
for b in ('prmbench', 'socratic'):
    c = C.E.load(b, C.M.PRMS[0]); off = c.off; keep = c.keep.astype(bool)
    ka = keep[off[:-1]]; n = np.diff(off)[ka]; o2 = np.r_[0, np.cumsum(n)]
    y = c.err.astype(float)[keep]; x = (y - y.mean())[:, None]; u = np.array([1.]); v = y.var()
    rho = {L: MK.rho(x, o2, u, L) / v for L in (1, 2, 3, 4)}; perm = {L: MK.rho(x, o2, u, L, perm=True) / v for L in (1, 2, 3, 4)}
    lc, clip = MK.corrected_lambda(rho[1] - perm[1], n)
    out[b] = dict(rho=rho, perm=perm, diff={L: rho[L] - perm[L] for L in rho}, geometric_from_lag1={L: rho[1] ** L for L in rho},
                  chain_mbar_at_lag1_lambda=MK.mbar(rho[1], n, 1), corrected_lambda=lc, corrected_pred={L: MK.predicted_corrected(lc, n, L) for L in rho},
                  errors_per_answer_mean=float(np.add.reduceat(y, o2[:-1]).mean()), clean_answers=float((np.add.reduceat(y, o2[:-1]) == 0).mean()))
    print(b, {k: (np.round(list(v_.values()), 3).tolist() if isinstance(v_, dict) else round(v_, 3)) for k, v_ in out[b].items()})
(HERE / 'LABEL_CHAIN.json').write_text(json.dumps(out, indent=1, default=float))

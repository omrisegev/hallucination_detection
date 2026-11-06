"""Q5 one label-free fix of the weight link: cross weights w_k = delta_k = psi_k + eta_k - 1 (Parisi 2014 SML: the vote
weights are the leading-eigenvector entries, proportional to 2*bal_acc - 1 = Youden J), instead of the log-odds
w_k = 1/2(logit psi_k + logit eta_k), which tracks the diagnostic odds ratio and can FALL when J rises. ONE change vs
C13 (and the same change on C10 as a control). Count k = round(sum P) unchanged. Also: within-AUC of the vote
posterior P itself (where the votes enter directly). Paired bootstrap with the repo's answer weights.
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import chain as CH  # noqa: E402  (loads the repo modules; parity asserted there)

E, S8, W, MS3 = CH.E, CH.S8, CH.W, CH.MS3


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    st, out = {}, {}
    for name, arm in (('C10', 'C10'), ('C13', 'GV')):
        r = MS3.carry(c, X, ab, arm)
        ref = CH.REF13[f'{bench}|{prm}|{rep}'][arm]
        st[name] = CH.stats(c, ans_eval, wk, r['rank'], r['F0'])
        assert abs(S8.point(c, st[name])['gap_prmscore'] - ref['gap_prmscore']) < 1e-9
        d = r['sp']['psi'] + r['sp']['eta'] - 1
        rk = r['XG'] @ d
        st[name + 'd'] = CH.stats(c, ans_eval, wk, rk, E.topk_flags(rk, off, r['k']))
        wa = E.per_answer_auc(c.err, r['P'], off, wk); wa[~ans_eval] = np.nan
        out[name] = dict(carry=S8.point(c, st[name]), delta_w=S8.point(c, st[name + 'd']), w_delta=d.tolist(),
                         P_within_auc=float(np.nanmean(wa)))
    out['C13d_minus_C13'] = S8.boot(c, st['C13d'], st['C13'], Wa)
    out['C13d_minus_C10'] = S8.boot(c, st['C13d'], st['C10'], Wa)
    out['C10d_minus_C10'] = S8.boot(c, st['C10d'], st['C10'], Wa)
    return out


if __name__ == '__main__':
    res = {}
    for b, p, rep in CH.CELLS:
        t = time.time(); res[f'{b}|{p}|{rep}'] = run(b, p, rep); print(b, p, rep, f'{time.time() - t:.0f}s', flush=True)
    (CH.OUT / 'FIX_DELTA.json').write_text(json.dumps(res, indent=1, default=float))

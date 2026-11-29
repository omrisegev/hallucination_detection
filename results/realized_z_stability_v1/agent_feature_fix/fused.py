"""Fused method of record (R0 -> L-SML on the pool -> GAP) with replaced cs/rz/rd columns; paired clustered bootstrap."""
from common import *


def fused_eval(P, cols, base_flags=None, draws=True):
    raw = SD.readout(P)
    for c, x in cols.items(): raw[:, {'cs': CS, 'rz': RZ, 'rd': RD}[c]] = x
    ev, s, f, X = S.step_eval(P, raw)
    return ev, s, f


def compare(P, arms, boot=None):
    """arms: name -> cols dict ('base' must be {}). Returns point, delta, CI vs base, fused within AUC."""
    bt = boot or S.Boot(P.group); fw = first_wrong(P); res, wa, Ws = {}, {}, {}
    for nm, cols in arms.items():
        ev, s, f = fused_eval(P, cols)
        res[nm] = RA.score_flags(P, f, bt.W, bt.gi); wa[nm] = within_auc(s, P.off, fw); Ws[nm] = ev['W']
    out = {}
    for nm in arms:
        row = {}
        for m in (['PRMScore'] if P.bench == 'prmbench' else ['SLA']):
            d = res[nm]['_boot'][m] - res['base']['_boot'][m]
            row[m] = float(res[nm]['_boot'][m][0]); row['d'] = float(d[0])
            row['ci'] = [float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))]
        row['fused_wauc'] = wa[nm]; row['W'] = Ws[nm]
        out[nm] = row
    return out

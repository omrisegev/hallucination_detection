"""Part 1b: label-free early/late pseudo-label schemes, with a position control.  python selfsup.py [bench prm] -> selfsup.json

Pseudo-sets per answer (kept steps): EARLY = first ceil(n/4), LATE = last ceil(n/4) (answers with n >= 2).
Mutual-contamination view (Scott 2013; Blanchard 2016): f_LATE = th_L f1 + (1-th_L) f0, f_EARLY = th_E f1 + (1-th_E) f0.
If the channel's class-conditional laws do NOT depend on position, then
  (i)  within-answer concordance P(x_late > x_early) - 1/2 = (th_L - th_E)(AUC_true - 1/2)  -> sign of the channel;
  (ii) argmax_t F_EARLY(t) - F_LATE(t) = argmax_t F0(t) - F1(t) = the Youden threshold of error vs valid, free of th.
Position drift (x moves with position even among valid steps) breaks both: that is the confound tested here.

Arms (all label-free inside one cell unless marked donor):
  C10        reference (GAP votes).
  S1-sign    C10 with member orientation from the pseudo concordance (members j>0; votes recomputed with GAP).
  S1-KS      C10 orientation; GAP votes replaced by x_j > t_j^KS (per channel; raw PRM p>.5 kept).
  S1-KS-don  same, t_j and the vote direction from the OTHER benchmark, same PRM (label-free DONOR calibration).
  S2-Y       C10 orientation; votes x_j > t_j, t_j = Youden threshold with C10's own posterior P as soft pseudo-labels
             (self-training, one step).  S2-Ypm: same with the two pseudo-classes reweighted to the SAME position
             distribution (relative-position deciles), so position alone cannot move t_j.
  BT         joint Bradley-Terry 'later looks worse' on far pairs (rel. gap >= .5): s_BT = X beta. A ranking only.
  POS        pure position control: score = relative position; count from C10 (last-k steps).
Labelled diagnostics per channel: true within-AUC (oriented), pseudo concordance, and the pseudo concordance among
VALID steps only (= drift, should be .5 if there is no position confound).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cc  # noqa: E402

E, S8 = cc.E, cc.S8


def blocks(d):
    """EARLY / LATE masks and per-answer index lists of kept steps (eval answers only)."""
    off, keep, ae = d['off'], d['keep'], d['ans_eval']
    early = np.zeros(len(keep), bool); late = np.zeros(len(keep), bool); A = []
    for a in range(len(off) - 1):
        if not ae[a]:
            continue
        idx = np.arange(off[a], off[a + 1])[keep[off[a]:off[a + 1]]]
        if len(idx) < 2:
            continue
        m = max(1, int(np.ceil(len(idx) / 4)))
        early[idx[:m]] = True; late[idx[-m:]] = True; A.append((idx[:m], idx[-m:], idx))
    return early, late, A


def concordance(x, A, mask=None):
    """Within-answer P(x_late > x_early) (+ties/2) over EARLY x LATE pairs; mask restricts both ends (diagnostic)."""
    num = den = 0.
    for e, l, _ in A:
        if mask is not None:
            e, l = e[mask[e]], l[mask[l]]
        if len(e) == 0 or len(l) == 0:
            continue
        D = x[l][:, None] - x[e][None, :]
        num += (D > 0).sum() + .5 * (D == 0).sum(); den += D.size
    return num / den if den else np.nan


def ks_threshold(x, early, late):
    """t maximizing F_EARLY(t) - F_LATE(t) (x oriented so that LATE is larger)."""
    t = np.unique(np.quantile(x[early | late], np.linspace(.01, .99, 197)))
    Fe = np.searchsorted(np.sort(x[early]), t, 'right') / early.sum()
    Fl = np.searchsorted(np.sort(x[late]), t, 'right') / late.sum()
    i = int(np.argmax(Fe - Fl)); return float(t[i]), float((Fe - Fl)[i])


def bt_fit(X, A, gap=.5, l2=1e-3, iters=50):
    """Joint Bradley-Terry on far pairs: P(later worse) = sigmoid(beta . (x_later - x_earlier)). Newton, no intercept."""
    D = []
    for _, _, idx in A:
        n = len(idx); rel = np.arange(n) / (n - 1)
        i, j = np.triu_indices(n, 1); m = rel[j] - rel[i] >= gap
        D.append(X[idx[j[m]]] - X[idx[i[m]]])
    D = np.vstack(D); D = np.vstack([D, -D]); y = np.r_[np.ones(len(D) // 2), np.zeros(len(D) // 2)]
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-D @ b)); g = D.T @ (p - y) / len(y) + l2 * b
        H = (D * (p * (1 - p))[:, None]).T @ D / len(y) + l2 * np.eye(len(b))
        step = np.linalg.solve(H, g); b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def rule_ks(d):
    """Label-free per-channel rule on the unoriented input X: vote_err = sgn * x > t (sgn from pseudo concordance)."""
    early, late, A = blocks(d); X = d['X']; R = {}
    for j in range(X.shape[1]):
        sg = 1. if concordance(X[:, j], A) >= .5 else -1.
        t, ks = ks_threshold(sg * X[:, j], early, late); R[j] = (sg, t, ks)
    return R


def youden_soft(x, w1, w0):
    o = np.argsort(x); xs = x[o]; F1 = np.cumsum(w1[o]) / w1.sum(); F0 = np.cumsum(w0[o]) / w0.sum()
    i = int(np.argmax(F0 - F1)); return float(xs[i]), float((F0 - F1)[i])


def rule_soft(d, posmatch):
    P, keep, Xo = d['f10']['P'], d['keep'] & np.repeat(d['ans_eval'], np.diff(d['off'])), d['Xo']
    w1, w0 = P * keep, (1 - P) * keep
    if posmatch:
        dec = np.minimum((d['relpos'] * 10).astype(int), 9); share = np.bincount(dec, keep, 10) / keep.sum()
        w1 = w1 * (share / np.maximum(np.bincount(dec, w1, 10), 1e-12) * w1.sum())[dec]
        w0 = w0 * (share / np.maximum(np.bincount(dec, w0, 10), 1e-12) * w0.sum())[dec]
    R = {}
    for j in range(Xo.shape[1]):
        t, ks = youden_soft(Xo[:, j], w1, w0); R[j] = (1., t, ks)
    return R


def votes_oriented(d, R):
    V = np.empty(d['Xo'].shape)
    for j in range(V.shape[1]):
        V[:, j] = d['V'][:, j] if j in d['ab'] else np.where(d['Xo'][:, j] > R[j][1], 1., -1.)
    return V


def votes_from_rule(d, R, orient_cols):
    """Votes in C10's oriented space. orient_cols: sign of Xo vs X per column (C10 orientation)."""
    X, ab = d['X'], d['ab']; V = np.empty(X.shape)
    for j in range(X.shape[1]):
        if j in ab:
            V[:, j] = d['V'][:, j]; continue
        sg, t, _ = R[j]
        V[:, j] = np.where(sg * X[:, j] > t, 1., -1.)
    return V


def run(d, donor=None):
    c, X, Xo, g = d['c'], d['X'], d['Xo'], d['g']
    err = c.err.astype(bool); early, late, A = blocks(d)
    osgn = np.sign([np.corrcoef(Xo[:, j], X[:, j])[0, 1] for j in range(X.shape[1])])   # C10 orientation vs input
    out = dict(pseudo_noise=dict(early_err=float(err[early].mean()), late_err=float(err[late].mean())))
    # per-channel diagnostics (labels only in true_auc / drift)
    valid = ~err; ch = []
    for j in range(X.shape[1]):
        wa = E.per_answer_auc(c.err, Xo[:, j], d['off'], d['wk']); wa[~d['ans_eval']] = np.nan
        ch.append(dict(col=j, c10_true_within_auc=float(np.nanmean(wa)), pseudo_conc_c10_oriented=concordance(Xo[:, j], A),
                       drift_valid_only=concordance(Xo[:, j], A, valid), err_only=concordance(Xo[:, j], A, err)))
    out['channels'] = ch
    rel = d['relpos']; pos_conc = concordance(rel, A)
    k10 = np.add.reduceat(d['f10']['P'], d['off'][:-1])
    arms = {'C10': cc.evaluate(d, d['f10']['rank'], k10)}
    arms['POS'] = cc.evaluate(d, rel + 1e-9 * d['f10']['rank'], k10)
    # S1-sign: pseudo-concordance orientation of every member j > 0
    Xs, Vs = Xo.copy(), d['V'].copy(); flipped = []
    for j in range(1, X.shape[1]):
        if concordance(Xo[:, j], A) < .5:
            flipped.append(j); Xs[:, j] = -Xs[:, j]
            Vs[:, j] = -Vs[:, j] if j in d['ab'] else np.where(S8.gap_flags(c, Xs[:, j]), 1., -1.)
    f = cc.G12.fit_from_votes(c, Xs, g, Vs)
    arms['S1-sign'] = cc.evaluate(d, f['rank'], np.add.reduceat(f['P'], d['off'][:-1]), P=f['P']); arms['S1-sign']['flipped'] = flipped
    arms['S1-sign']['prev'] = f['prev']
    # S1-KS (in-cell) and donor
    for name, R in (('S1-KS', rule_ks(d)),) + ((('S1-KS-don', donor),) if donor is not None else ()):
        V = votes_from_rule(d, R, osgn)
        f = cc.G12.fit_from_votes(c, Xo, g, V)
        arms[name] = cc.evaluate(d, f['rank'], np.add.reduceat(f['P'], d['off'][:-1]), P=f['P'])
        arms[name].update(prev=f['prev'], vote_rate=float((V[:, [j for j in range(X.shape[1]) if j not in d['ab']]] > 0).mean()),
                          sign_conflicts_vs_c10=int(sum(R[j][0] != osgn[j] for j in R if j not in d['ab'])),
                          thresholds=[round(R[j][1], 3) for j in sorted(R)], ks=[round(R[j][2], 3) for j in sorted(R)])
    for name, pm in (('S2-Y', False), ('S2-Ypm', True)):
        R = rule_soft(d, pm); V = votes_oriented(d, R)
        f = cc.G12.fit_from_votes(c, Xo, g, V)
        arms[name] = cc.evaluate(d, f['rank'], np.add.reduceat(f['P'], d['off'][:-1]), P=f['P'])
        arms[name].update(prev=f['prev'], vote_rate=float((V[:, [j for j in range(X.shape[1]) if j not in d['ab']]] > 0).mean()),
                          sign_conflicts_vs_c10=0, thresholds=[round(R[j][1], 3) for j in sorted(R)])
    arms['C10']['prev'] = d['f10']['prev']
    # BT joint ranking + C10 count
    b = bt_fit(X, A); sbt = X @ b
    arms['BT'] = cc.evaluate(d, sbt, k10)
    cs = [np.corrcoef(sbt[i], rel[i])[0, 1] for _, _, i in A if len(i) >= 4]
    arms['BT'].update(beta=np.round(b, 3).tolist(), mean_within_corr_with_pos=float(np.nanmean(cs)),
                      pseudo_conc=concordance(sbt, A))
    arms['POS']['pseudo_conc'] = pos_conc
    arms['C10']['pseudo_conc'] = concordance(d['f10']['rank'], A)
    for a in arms:
        if a != 'C10':
            arms[a]['minus_C10'] = cc.boot_vs(d, arms[a]['_st'], arms['C10']['_st'])
    for a in arms:
        arms[a].pop('_st')
    out['arms'] = arms; out['truth'] = cc.label_truth(d)
    return out


def main():
    cells = cc.CELLS if len(sys.argv) == 1 else [tuple(sys.argv[1:3])]
    D = {f'{b}_{p}': pickle.load(open(HERE / 'cache' / f'{b}_{p}.pkl', 'rb')) for b, p, *_ in cc.CELLS}
    rules = {k: rule_ks(d) for k, d in D.items()}
    res = {}
    for b, p, *_ in cells:
        key = f'{b}_{p}'; other = f"{'socratic' if b == 'prmbench' else 'prmbench'}_{p}"
        r = res[key] = run(D[key], donor=rules[other])
        print(key, 'truth', r['truth'], 'pseudo noise', r['pseudo_noise'], flush=True)
        for a, o in r['arms'].items():
            print(f"  {a:10s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f} mae {o['mae_k']:.2f}"
                  f" prev {o.get('prev', float('nan')):.3f}" + (f" d {o['minus_C10']['delta']:+.2f}{np.round(o['minus_C10']['ci'], 2)}" if 'minus_C10' in o else '')
                  + (f" pseudo {o['pseudo_conc']:.3f}" if 'pseudo_conc' in o else '')
                  + (f" corr_pos {o['mean_within_corr_with_pos']:.2f}" if 'mean_within_corr_with_pos' in o else '')
                  + (f" conflicts {o['sign_conflicts_vs_c10']} voterate {o['vote_rate']:.3f}" if 'vote_rate' in o else '')
                  + (f" flipped {o['flipped']}" if 'flipped' in o else ''), flush=True)
        for chd in r['channels']:
            print(f"   col {chd['col']:2d} trueAUC {chd['c10_true_within_auc']:.3f} pseudo {chd['pseudo_conc_c10_oriented']:.3f}"
                  f" drift(valid) {chd['drift_valid_only']:.3f} err-only {chd['err_only']:.3f}", flush=True)
    if len(sys.argv) == 1:
        (HERE / 'selfsup.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()

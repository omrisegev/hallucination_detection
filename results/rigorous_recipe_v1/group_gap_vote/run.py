"""Step 508 (Omri 2026-11-06): the group's vote = GAP on the group's own continuous score, instead of the majority of
its members' GAP votes. ONE change vs C10 (orientation_c10/run.py:method_c10, min k = 0).

In C10 each group already has a continuous score: xs_k = mean of its oriented members (C10 signs), standardized; it
is the score the ranking uses (rank = sum_k w_k xs_k). The vote that feeds the cross-group spectral fit, however, is the
majority of the members' GAP votes (tie -> -1, i.e. AND in pairs). Arms:
  C10       majority of member GAP votes (parity: bit-identical to method_c10)
  GV        every group votes GAP(xs_k): the ranking side and the vote side now use the same group score, and the
            even-group tie disappears (a continuous mean has no ties)
  GV_PRM    as GV, except the group holding the PRM keeps C10's majority vote, so the raw PRM's absolute vote p > .5
            stays in play (separates the PRM-pair effect from the rest)
Unchanged: partition, orientation and C10 member flips, group scores, cross-group spectral fit (Jaffe 2015), ranking
formula, count k = round(sum posterior), min k = 0. Changing the votes changes psi/eta, hence the ranking weights w_k.
Labels: scoring and functions named label_* only.
python run.py [bench prm rep] -> RESULTS.json, run.log (stdout)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402
from spectral_utils.binary_view_estimation import rank_one_offdiag  # noqa: E402

_s = importlib.util.spec_from_file_location('rr_c10_run', HERE.parent / 'orientation_c10/run.py')
R10 = importlib.util.module_from_spec(_s); sys.modules['rr_c10_run'] = R10; _s.loader.exec_module(R10)
W, E, S8, M, SC, K = R10.W, C.E, C.S8, C.M, C.SC, C.K
REF10 = json.loads((HERE.parent / 'orientation_c10/RESULTS.json').read_text())
ARMS = ('C10', 'GV', 'GV_PRM')


def method(c, X, ab, arm):
    """method_c10 with the group-vote rule as the only switch."""
    off = c.off
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None
    VG, XG, MAJ, info = [], [], [], []
    for k in groups:
        idx = np.flatnonzero(g == k)
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, _ = R10.group_flips(Xo[:, idx], la, s)
            for col in idx[fl]:
                Xo[:, col] = -Xo[:, col]
                V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
        if 0 in idx: ag = len(VG)
        xs = Xo[:, idx].mean(1); xs = (xs - xs.mean()) / xs.std()
        maj = np.where(V[:, idx].mean(1) > 0, 1., -1.)
        gv = np.where(S8.gap_flags(c, xs), 1., -1.)
        use_gv = arm == 'GV' or (arm == 'GV_PRM' and 0 not in idx)
        VG.append(gv if use_gv else maj); XG.append(xs); MAJ.append(maj)
        tie = (V[:, idx].mean(1) == 0)
        info.append(dict(cols=idx.tolist(), size=len(idx), agree_gv_majority=float((gv == maj).mean()),
                         tie_share=float(tie.mean()), rate_maj=float((maj > 0).mean()), rate_gv=float((gv > 0).mean()), _tie=tie))
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    rank = XG @ W.lw(sp['psi'], sp['eta'])
    ksum = np.add.reduceat(P, off[:-1])
    F0 = E.topk_flags(rank, off, np.rint(ksum).astype(int))
    u = rank_one_offdiag(np.cov(VG.T), anchor=ag)
    return dict(rank=rank, F0=F0, P=P, prev=float(sp['prevalence']), K=int(VG.shape[1]), cross_w=W.lw(sp['psi'], sp['eta']),
                psi=sp['psi'], eta=sp['eta'], cross_residual=R10.offdiag_residual(np.cov(VG.T), u), groups=info, ag=ag, VG=VG)


def label_votes(c, ans_eval, VG):
    """Labelled diagnostic: TPR / FPR / Youden J of each group vote on kept, evaluated steps."""
    m = c.keep.astype(bool) & np.repeat(ans_eval, np.diff(c.off)); e = c.err.astype(bool)[m]
    out = []
    for k in range(VG.shape[1]):
        v = VG[m, k] > 0; tpr, fpr = float(v[e].mean()), float(v[~e].mean()); out.append(dict(tpr=tpr, fpr=fpr, J=tpr - fpr))
    return out


def label_ties(c, ans_eval, tie):
    m = c.keep.astype(bool) & np.repeat(ans_eval, np.diff(c.off)) & tie
    return float(c.err.astype(bool)[m].mean()) if m.any() else None


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]
    ref = R10.method_c10(c, X, ab, flip=True)
    res, stt = {}, {}
    for arm in ARMS:
        r = method(c, X, ab, arm)
        if arm == 'C10':
            assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['F0'], ref['F0']), f'parity {bench} {prm} {rep}'
        stt[arm] = st(r['rank'], r['F0'])
        kf = np.add.reduceat((r['F0'] & keep).astype(int), off[:-1])
        o = dict(**S8.point(c, stt[arm]), prev=r['prev'], K=r['K'], cross_w=np.round(r['cross_w'], 3).tolist(),
                 cross_residual=r['cross_residual'], flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                 label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                 zero_flag_answers=float((kf[ka] == 0).mean()),
                 groups=[{k: v for k, v in gi.items() if not k.startswith('_')} for gi in r['groups']],
                 prm_group=r['ag'], label_group_votes=label_votes(c, ans_eval, r['VG']))
        if arm == 'C10':
            o['label_err_rate_on_ties'] = [label_ties(c, ans_eval, gi['_tie']) for gi in r['groups']]
        res[arm] = o
    s_auto, _ = S8.auto(E.channels(c, 'N16'), E.answer_z(c.arms[K.prm_arm(c)], off))
    stt['AUTO+GAP'] = st(s_auto, S8.gap_flags(c, s_auto)); res['AUTO+GAP'] = S8.point(c, stt['AUTO+GAP'])
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    for a in ('GV', 'GV_PRM'):
        res[a]['minus_C10'] = S8.boot(c, stt[a], stt['C10'], Wa)
        res[a]['minus_AUTO'] = S8.boot(c, stt[a], stt['AUTO+GAP'], Wa)
    res['GV_PRM']['minus_GV'] = S8.boot(c, stt['GV_PRM'], stt['GV'], Wa)
    ref_json = REF10[f'{bench}|{prm}|{rep}']['C10_0']
    assert abs(res['C10']['gap_prmscore'] - ref_json['gap_prmscore']) < 1e-9
    res['_label'] = dict(true_prev=float(err[keep].mean()))
    return res


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('prmbench', p, 'R0') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(f"{b} {p} {rep} {time.time() - t:.0f}s parity OK true prev {r['_label']['true_prev']:.3f} AUTO {r['AUTO+GAP']['gap_prmscore']:.2f}", flush=True)
        for a in ARMS:
            o = r[a]
            line = (f"   {a:7s} PRMS {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} prev {o['prev']:.3f} fl/err {o['flags_over_errors']:.2f}"
                    f" mae {o['mae_k']:.2f} rho_k {o['label_rho_k']:.3f} cross_res {o['cross_residual']:.3f} w {o['cross_w']}")
            for k in ('minus_C10', 'minus_GV'):
                if k in o:
                    line += f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)} auc {o[k]['auc']['delta']:+.4f}"
            print(line, flush=True)
        print('   groups (size, agree GV/maj, tie share, err rate on ties [labelled]):',
              [(gi['size'], round(gi['agree_gv_majority'], 3), round(gi['tie_share'], 3), None if t_ is None else round(t_, 3))
               for gi, t_ in zip(r['C10']['groups'], r['C10']['label_err_rate_on_ties'])], flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

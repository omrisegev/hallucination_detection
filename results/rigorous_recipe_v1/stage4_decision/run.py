"""Stage 4 of the rigorous recipe: the decision rule, on both carries C10 and C13 (Omri 2026-11-06).

Only the last layer changes. The carry's ranking r (= sum_k w_k xs_k) and its per-step posterior P (spectral
cross-group fit, naive Bayes) are reused unchanged; the rule that turns them into flags is the arm.

Theory. PRMScore = 50 (F1_valid + F1_error) on counts pooled over ALL steps of the benchmark. Such a pooled F1 does
not decompose over answers; for calibrated probabilities its Bayes-optimal rule is a single global threshold on the
probability (Lipton, Elkan & Naryanaswamy 2014). Label-free choice of the threshold ("plug-in"): treat q as soft truth,
E[TP_valid] = sum_unflagged (1-q), E[FP_valid] = sum_unflagged q, E[TN] = sum_flagged q, E[FN] = sum_flagged (1-q),
and maximize the PRMScore of the expected counts (count_calibration_v1/calib.py:plug_in, reused).

Arms (one change each against (a); Omri 2026-11-06: hybrid primary, direct alongside, max(1) and the labelled oracle
are references only, carries C10 and C13 only):
  a        the carry: k_a = round(sum_answer P), min k = 0, flags = top-k_a by r                     (parity arm)
  b1h      hybrid global threshold: k_a = #{steps of a with P > t}, flags = top-k_a by r; t = plug-in argmax of the
           expected PRMScore of THESE flags under q = P. Changes only the count; the ranking stays r.
  b1d      direct global threshold: flags = {P > t}, t = plug-in argmax under q = P. Count AND location from P
           (within-AUC is then that of P, ties broken by r).
  b2       isotonic: q_iso = increasing isotonic regression of P on r over the cell's scored steps (label-free,
           sum preserved), flags = {q_iso > t}, t = plug-in argmax under q = q_iso. Because q_iso is monotone in r,
           {q_iso > t} = {r > r_t}: a global threshold on the ranking score itself; hybrid and direct coincide.
  ref_max1_<a|b1h|b2>   the same rule with at least one flag per answer (top-1 by r), t re-optimized under the
           same plug-in. Labelled reference: a declared benchmark prior, never a candidate.
  ref_oracle_<b1h|b1d|b2>  the best threshold of the same family chosen WITH labels (true PRMScore) on the same
           grid. Labelled ceiling: it shows what is lost through the posterior's miscalibration; never a candidate.
Plug-in objective: kept steps of the evaluated answers. Socratic's official count also adds empty steps (predicted
incorrect, label-dependent); they are a constant the label-free objective cannot see and are left out of it.
Threshold grid: unique values of 1000 quantiles of the score on scored steps, plus "flag nothing".
Diagnostics per arm: PRMScore, within-AUC, flags/err, zero-flag answer share, labelled count MAE and Spearman, the
plug-in's own predicted PRMScore against the realized one, and on Socratic the answers whose true count exceeds
GAP's cap min(ceil(n/2), n-1): share, and per rule the error recall there and the share flagged above the cap.
Calibration (labelled): reliability (10 equal-width bins, stage 3's definition) of P and of q_iso.
Contrasts (paired bootstrap, 2000 draws, source-grouped on Socratic, threshold held fixed): every arm minus (a);
C13 minus C10 under each rule. CIs do not include threshold refitting (declared; refit bootstrap at the end of line).
Parity: carries via markov_stage3/run.py:carry, asserted against group_gap_vote/run.py:method and both RESULTS.json;
vectorized top-k asserted equal to E.topk_flags at every chosen threshold.
python run.py -> RESULTS.json, run.log (stdout)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
RR = HERE.parent


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


S3 = _load('rr_markov_stage3_run', RR / 'markov_stage3/run.py')
CAL = _load('rr_count_calibration', RR.parent / 'count_calibration_v1/calib.py')
G, W, E, S8, M = S3.G, S3.W, S3.E, S3.S8, S3.M
REF10, REF13 = S3.REF10, S3.REF13
REFGV = json.loads((RR / 'group_gap_vote/RESULTS.json').read_text())
CARRIES = S3.CARRIES
NGRID = 1000


def within_order(score, off):
    """0-based position of each step in its answer when sorted by descending score (stable: ties by position),
    matching E.topk_flags."""
    n = np.diff(off); aid = np.repeat(np.arange(len(n)), n)
    o = np.lexsort((-score, aid))
    pos = np.empty(len(score), int); pos[o] = np.arange(len(score)) - off[aid[o]]
    return pos, aid


def label_reliability(p, err, m, bins=10):
    return S3.label_reliability(p, err, m, bins)


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off; n = np.diff(off)
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    mstep = keep & np.repeat(ans_eval, n)
    cap = np.minimum(np.ceil(n / 2), n - 1).astype(int); over = ka & (tk > cap)
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    key = f'{bench}|{prm}|{rep}'

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    def true_score(F):
        return float(E.official_from_counts((E.counts_by_answer(c, F) * ans_eval[:, None]).sum(0), c.bench)) * (1. if bench == 'prmbench' else 100.)

    def plug(q, F):
        return CAL.plug_in(q[mstep], F[mstep])

    def summarize(s, F, extra=None):
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        o = dict(**S8.point(c, s), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                 zero_flag_answers=float((kf[ka] == 0).mean()), label_mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                 label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic), mean_k=float(kf[ka].mean()))
        if over.any():
            mo = np.repeat(over, n) & keep
            o['over_cap'] = dict(share_answers=float(over.sum() / ka.sum()), error_recall=float((F & err & mo).sum() / (err & mo).sum()),
                                 flagged_above_cap=float((kf[over] > cap[over]).mean()))
        if extra:
            o.update(extra)
        return o

    res = dict(_label=dict(step_err_rate=float(err[mstep].mean()), over_cap_share=float(over.sum() / ka.sum())))
    for cname, arm in CARRIES.items():
        r = S3.carry(c, X, ab, arm); ref = G.method(c, X, ab, arm)
        assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['F0'], ref['F0']) and np.array_equal(r['P'], ref['P']), f'parity {cname} {key}'
        rank, P, F0 = r['rank'], r['P'], r['F0']
        pos, aid = within_order(rank, off)
        top1 = pos == 0

        def hyb(k):
            Fh = pos < np.repeat(k, n)
            return Fh
        assert np.array_equal(hyb(r['k']), F0), f'vectorized top-k parity {cname} {key}'
        stc = st(rank, F0); o = {'a': summarize(stc, F0, dict(plug_in_pred=plug(P, F0)))}
        refj = REF10[key]['C10_0'] if cname == 'C10' else REF13[key]['GV']
        assert abs(o['a']['gap_prmscore'] - refj['gap_prmscore']) < 1e-9, f'json parity {cname} {key}'

        iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(rank[mstep], P[mstep])
        qiso = iso.predict(rank)
        diag = dict(prevalence=float(r['sp']['prevalence']), pi=r['pi'], K=int(r['VG'].shape[1]),
                    n_distinct_P=int(len(np.unique(np.round(P[mstep], 12)))),
                    sumP=float(P[mstep].sum()), sum_qiso=float(qiso[mstep].sum()),
                    collapse=bool(r['sp']['prevalence'] > .5 or (r['ag'] is not None and r['w'][r['ag']] < 0)),
                    label_rel_P=label_reliability(P, err, mstep), label_rel_qiso=label_reliability(qiso, err, mstep))
        # rule families: threshold value -> flags
        gP = np.r_[np.unique(np.quantile(P[mstep], np.linspace(0, 1, NGRID))), np.inf]
        gR = np.r_[np.unique(np.quantile(rank[mstep], np.linspace(0, 1, NGRID))), np.inf]
        fam = {
            'b1h': (gP, P, lambda t: hyb(np.add.reduceat((P > t).astype(int), off[:-1]))),
            'b1d': (gP, P, lambda t: P > t),
            'b2': (gR, qiso, lambda t: rank > t),
        }
        fam_m1 = {
            'a': (np.array([0.]), P, lambda t: hyb(np.maximum(r['k'], 1))),
            'b1h': (gP, P, lambda t: hyb(np.maximum(np.add.reduceat((P > t).astype(int), off[:-1]), 1))),
            'b2': (gR, qiso, lambda t: (rank > t) | top1),
        }
        scores = {'b1h': rank, 'b1d': P + 1e-9 * (rank - rank.min()) / np.ptp(rank), 'b2': rank}
        stt = {'a': stc}

        def add_arm(nm, F, score, extra):
            s = st(score, F); stt[nm] = s
            o[nm] = summarize(s, F, extra); o[nm]['minus_a'] = S8.boot(c, s, stc, Wa)
        for nm, (grid, q, rule) in fam.items():
            pv = np.array([plug(q, rule(t)) for t in grid]); i = int(np.argmax(pv)); t = grid[i]; F = rule(t)
            if nm == 'b1h':
                kk = np.add.reduceat((P > t).astype(int), off[:-1])
                assert np.array_equal(F, E.topk_flags(rank, off, kk)), f'topk parity b1h {cname} {key}'
            tv = np.array([true_score(rule(tt)) for tt in grid]); j = int(np.argmax(tv))
            add_arm(nm, F, scores[nm], dict(t=float(t), plug_in_pred=float(pv[i]), t_quantile=float((q[mstep] if nm != 'b2' else rank[mstep]).__le__(t).mean()),
                                            label_curve=dict(plug=pv[::max(1, len(pv) // 100)].tolist(), true=tv[::max(1, len(tv) // 100)].tolist())))
            Fo = rule(grid[j])
            add_arm(f'ref_oracle_{nm}', Fo, scores[nm], dict(t=float(grid[j]), t_quantile_gap_to_plugin=float(abs(j - i) / len(grid))))
        for nm, (grid, q, rule) in fam_m1.items():
            pv = np.array([plug(q, rule(t)) for t in grid]); i = int(np.argmax(pv)); F = rule(grid[i])
            add_arm(f'ref_max1_{nm}', F, rank, dict(t=float(grid[i]), plug_in_pred=float(pv[i])))
        o['_diag'] = diag; o['_stt'] = stt
        res[cname] = o
    # C13 minus C10 under each rule
    res['C13_minus_C10'] = {nm: S8.boot(c, res['C13']['_stt'][nm], res['C10']['_stt'][nm], Wa) for nm in res['C10']['_stt']}
    for cn in CARRIES:
        res[cn].pop('_stt')
    res['_ref_auto_gap'] = REFGV[key]['AUTO+GAP']['gap_prmscore']
    return res


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t0 = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(f"{b} {p} {rep} {time.time() - t0:.0f}s parity OK | step err {r['_label']['step_err_rate']:.3f} over-cap answers {r['_label']['over_cap_share']:.3f}"
              f" | AUTO+GAP {r['_ref_auto_gap']:.2f}", flush=True)
        for cn in CARRIES:
            o = r[cn]; d = o['_diag']
            print(f"  {cn}: prev {d['prevalence']:.3f} K {d['K']} distinct P {d['n_distinct_P']} collapse {d['collapse']}"
                  f" ECE P {d['label_rel_P']['ece']:.3f} qiso {d['label_rel_qiso']['ece']:.3f}", flush=True)
            for nm, x in o.items():
                if nm.startswith('_'):
                    continue
                line = (f"     {nm:15s} {x['gap_prmscore']:6.2f} wAUC {x['within_auc']:.3f} fl/err {x['flags_over_errors']:.2f}"
                        f" zero {x['zero_flag_answers']:.3f} mae {x['label_mae_k']:.2f} rho {x['label_rho_k']:.3f}")
                if 'plug_in_pred' in x:
                    line += f" pred {x['plug_in_pred']:.2f}"
                if 't_quantile' in x:
                    line += f" tq {x['t_quantile']:.3f}"
                if 'minus_a' in x:
                    m_ = x['minus_a']['official']; line += f"  d {m_['delta']:+.2f}{np.round(m_['ci'], 2)}"
                if 'over_cap' in x:
                    line += f" | overcap rec {x['over_cap']['error_recall']:.2f} >cap {x['over_cap']['flagged_above_cap']:.2f}"
                print(line, flush=True)
        print('  C13-C10:', {k: (round(v['official']['delta'], 2), np.round(v['official']['ci'], 2).tolist()) for k, v in r['C13_minus_C10'].items()
                              if not k.startswith('ref_')}, flush=True)
    if len(sys.argv) == 1:
        (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

"""count_decomposition_v1 diagnostic, as frozen in PROTOCOL.json.   python decompose.py  -> RESULTS.json, run.log"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'raw_prm_count_socratic_v1'))
import confirm as CF  # noqa: E402
RC, SC, M, S1, K, S8, E = CF.RC, CF.SC, CF.M, CF.S1, CF.K, CF.S8, CF.E
REF = json.loads((HERE.parent / 'raw_prm_count_socratic_v1/RESULTS.json').read_text())
RATIOS = np.round(np.arange(.5, 2.0001, .05), 2)


def setup(bench):
    src, raw, c0 = {}, [], None
    for p in M.PRMS:
        c = E.load(bench, p); c0 = c0 or c
        src[f'PRM_{p}'] = E.answer_z(c.arms[K.prm_arm(c)], c.off); src[f'TELE_{p}'] = c.arms['TELE_N16']
        r = np.load(RC.DATA / f'ABL5_SCORES_{p}.npz')['native_error_flag'].astype(bool) if bench == 'prmbench' else c.arms['PRMPROB'] > .5
        raw.append(np.where(r, 1., -1.))
    c = c0; off = c.off; names = list(src)
    C8 = np.column_stack([E.answer_z(src[n], off) for n in names])
    V = np.column_stack([np.where(M.gap_flags(c, src[n]), 1., -1.) for n in names]); N = np.column_stack(raw)
    tele = [names.index(f'TELE_{p}') for p in M.PRMS]
    s, _ = S8.fit(V, anchor=V.mean(1)); rank = s + 1e-6 * C8.mean(1)
    X = np.column_stack([N, V[:, tele]]); sp = M.spectral_binary(X, anchor=M.PRMS.index('qwen_prm_72b'))
    p = SC.posterior(X, sp['psi'], sp['eta'], float(sp['prevalence']))
    return c, rank, np.add.reduceat(p, off[:-1]), float(sp['prevalence'])


def main():
    res = {}
    for bench in ('prmbench', 'socratic'):
        c, rank, kh, prev = setup(bench); off = c.off; n = np.diff(off)
        _, ans_eval = K.eval_rows(c, bench)
        keep = c.keep.astype(bool); err = c.err.astype(bool)
        sa = c.keep[off[:-1]].astype(bool) & ans_eval                      # scored answers
        tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[sa].sum())

        def score(k):
            f = E.topk_flags(rank, off, k); C = E.counts_by_answer(c, f) * ans_eval[:, None]
            tp, fp, tn, fn = C.sum(0)
            return dict(prmscore=float(E.official_from_counts(C.sum(0), bench)) * (1. if bench == 'prmbench' else 100.),
                        flags=int(tn + fn), hits=int(tn), errors=int(tn + fp),
                        f1_err=float(2 * tn / (2 * tn + fp + fn)), f1_valid=float(2 * tp / (2 * tp + fp + fn)))

        def total(k):
            return int(np.minimum(k, n)[sa].sum())

        def rescale(A, B, min1):
            mk = lambda s: np.maximum(1 if min1 else 0, np.rint(s * A)).astype(int)
            lo, hi = 0., 1.
            while total(mk(hi)) < B and hi < 1e6:
                hi *= 2
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if total(mk(mid)) < B else (lo, mid)
            return min((mk(lo), mk(hi)), key=lambda k: abs(total(k) - B))

        k_ours = np.maximum(1, np.rint(kh)).astype(int); k_gap = E.gap_counts(E.answer_z(rank, off), off)
        b_ours = total(k_ours)
        cells = {'GAP': k_gap, 'OURS': k_ours, 'TRUE': tk,
                 'OURS_ALLOC@TRUE_BUDGET': rescale(kh, n_err, True), 'TRUE_ALLOC@OURS_BUDGET': rescale(tk.astype(float), b_ours, False),
                 'GAP_ALLOC@TRUE_BUDGET': rescale(k_gap.astype(float), n_err, True)}
        out = {k: score(v) for k, v in cells.items()}
        S1.gate(f'{bench} OURS', out['OURS']['prmscore'], REF[bench]['REPLACE8']['prmscore'])
        S1.gate(f'{bench} GAP', out['GAP']['prmscore'], REF[bench]['GAP']['prmscore'])
        curve = {}
        for nm, A, m1 in (('OURS', kh, True), ('TRUE', tk.astype(float), False)):
            curve[nm] = [dict(ratio=float(r), **score(rescale(A, int(round(r * n_err)), m1))) for r in RATIOS]
        best = max(curve['OURS'], key=lambda d: d['prmscore'])
        out['OURS_ALLOC@BEST_BUDGET'] = dict(best)
        gap = out['TRUE']['prmscore'] - out['OURS']['prmscore']
        res[bench] = dict(cells=out, curve=curve, n_errors=n_err, budget_ours=b_ours, budget_ratio_ours=b_ours / n_err,
                          budget_ratio_gap=total(k_gap) / n_err, prevalence_est=prev, prevalence_true=float(err[keep].mean()),
                          B1=(out['OURS_ALLOC@TRUE_BUDGET']['prmscore'] - out['OURS']['prmscore']) / gap,
                          B2=(out['TRUE_ALLOC@OURS_BUDGET']['prmscore'] - out['OURS']['prmscore']) / gap,
                          best_ratio_ours=best['ratio'], best_ratio_true=max(curve['TRUE'], key=lambda d: d['prmscore'])['ratio'])
        print(bench, f"errors {n_err}  our budget/errors {b_ours / n_err:.2f}  GAP {total(k_gap) / n_err:.2f}  prevalence est {prev:.3f} true {res[bench]['prevalence_true']:.3f}")
        for k, v in out.items():
            print(f"  {k:24s} {v['prmscore']:.2f}  flags {v['flags']:6d} hits {v['hits']:6d} F1_err {v['f1_err']:.3f} F1_valid {v['f1_valid']:.3f}" + (f"  ratio {v['ratio']}" if 'ratio' in v else ''))
        print(f"  B1 budget share {res[bench]['B1']:.2f}  B2 allocation share {res[bench]['B2']:.2f}  best ratio ours {best['ratio']} true {res[bench]['best_ratio_true']}", flush=True)
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

"""rate_allocation_v1, as frozen in PROTOCOL.json.   python rate.py  -> RESULTS.json, run.log"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'answer_allocation_v1'))
import alloc as A  # noqa: E402
D, M, S1, K, S8, E = A.D, A.M, A.S1, A.K, A.S8, A.E
REF = json.loads((HERE.parent / 'answer_allocation_v1/RESULTS.json').read_text())


def run(bench):
    c, rank, kh, prev = D.setup(bench); off = c.off; n = np.diff(off)
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids])
    _, ans_eval = K.eval_rows(c, bench)
    keep = c.keep.astype(bool); err = c.err.astype(bool)
    sa = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[sa].sum())
    nk = np.add.reduceat(keep.astype(int), off[:-1]); true_rate = tk / np.maximum(nk, 1)
    P, _ = A.raw_probs(bench, c)
    Ssum = np.add.reduceat(P * keep[:, None], off[:-1], axis=0)
    sum_mean = (Ssum / Ssum[sa].mean(0)).mean(1)
    R = Ssum / np.maximum(nk, 1)[:, None]; R = R / R[sa].mean(0)
    rate = R.mean(1)
    fused, meta = S8.fit(R[sa], anchor=rate[sa])
    rate_lsml = rate.copy()
    rate_lsml[sa] = np.sort(rate[sa])[(rankdata(fused, method='ordinal') - 1).astype(int)]

    def total(k):
        return int(np.minimum(k, n)[sa].sum())

    def rescale(Av, B, min1):
        mk = lambda s: np.maximum(1 if min1 else 0, np.rint(s * Av)).astype(int)
        lo, hi = 0., 1.
        while total(mk(hi)) < B and hi < 1e6:
            hi *= 2
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if total(mk(mid)) < B else (lo, mid)
        return min((mk(lo), mk(hi)), key=lambda k: abs(total(k) - B))

    wa = E.per_answer_auc(c.err, rank, off, None); wa[~ans_eval] = np.nan
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    st_of = lambda k: (wa, E.counts_by_answer(c, E.topk_flags(rank, off, k)) * ans_eval[:, None])
    k_ours = np.maximum(1, np.rint(kh)).astype(int); B = total(k_ours)
    B_prev = int(round(prev * int(keep[np.repeat(sa, n)].sum())))
    k_gap = E.gap_counts(E.answer_z(rank, off), off)
    sig = {'OURS': kh, 'SUM_MEAN': sum_mean, 'RATE_MEAN': rate, 'RATE_LSML': rate_lsml, 'LEN': nk.astype(float),
           'UNIFORM': np.ones(len(n)), 'TRUE_ALLOC': tk.astype(float)}
    ks = {'GAP': k_gap, 'OURS': k_ours}
    for nm in ('SUM_MEAN', 'RATE_MEAN', 'RATE_LSML', 'LEN', 'UNIFORM'):
        ks[nm] = rescale(sig[nm], B, True)
    ks['TRUE_ALLOC'] = rescale(sig['TRUE_ALLOC'], B, False)
    ks['RATE_MEAN@PREV'] = rescale(rate, B_prev, True); ks['RATE_LSML@PREV'] = rescale(rate_lsml, B_prev, True)
    st = {k: st_of(v) for k, v in ks.items()}
    out = {}
    for nm, s in st.items():
        C = s[1].sum(0); tp, fp, tn, fn = C
        o = dict(prmscore=S8.point(c, s)['gap_prmscore'], flags=int(tn + fn), hits=int(tn),
                 flags_over_errors=float((tn + fn) / n_err), f1_err=float(2 * tn / (2 * tn + fp + fn)),
                 f1_valid=float(2 * tp / (2 * tp + fp + fn)),
                 spearman_k_true=float(spearmanr(ks[nm][sa], tk[sa]).statistic))
        if nm in sig and nm != 'UNIFORM':
            o['spearman_signal_true'] = float(spearmanr(sig[nm][sa], tk[sa]).statistic)
            o['spearman_signal_truerate'] = float(spearmanr(sig[nm][sa], true_rate[sa]).statistic)
        for r in ('GAP', 'OURS', 'SUM_MEAN', 'RATE_MEAN'):
            if nm != r:
                o[f'minus_{r}'] = S8.boot(c, s, st[r], Wa)['official']
        out[nm] = o
    for nm, ref in (('OURS', 'OURS'), ('GAP', 'GAP'), ('SUM_MEAN', 'MEAN')):
        S1.gate(f'{bench} {nm}', out[nm]['prmscore'], REF[bench][ref]['prmscore'])
    out['_info'] = dict(n_errors=n_err, budget_ours=B, budget_prev=B_prev, lsml_K=int(meta['K']),
                        lsml_c=np.asarray(meta['c']).tolist(), spearman_lsml_rate=float(spearmanr(fused, rate[sa]).statistic),
                        spearman_len_true=float(spearmanr(nk[sa], tk[sa]).statistic),
                        spearman_R_true=[float(spearmanr(R[sa, j], tk[sa]).statistic) for j in range(R.shape[1])])
    return out


def main():
    res = {}
    for b in ('prmbench', 'socratic'):
        res[b] = r = run(b); print(b, r['_info'])
        for nm, o in r.items():
            if nm == '_info':
                continue
            print(f"{b:9s} {nm:15s} {o['prmscore']:.2f} fl/err {o['flags_over_errors']:.2f} F1e {o['f1_err']:.3f} rho_k {o['spearman_k_true']:.3f}"
                  + (f" rho_sig {o['spearman_signal_true']:.3f} rho_rate {o['spearman_signal_truerate']:.3f}" if 'spearman_signal_true' in o else '')
                  + ''.join(f"  -{x} {o['minus_' + x]['delta']:+.2f}{np.round(o['minus_' + x]['ci'], 2)}" for x in ('OURS', 'SUM_MEAN', 'RATE_MEAN') if 'minus_' + x in o), flush=True)
    d = lambda b, a, r: res[b][a][f'minus_{r}']
    B2 = ('prmbench', 'socratic')
    res['readings'] = dict(R1=d('prmbench', 'RATE_MEAN', 'OURS')['ci'][0] > 0,
                           R2=all(d(b, 'RATE_MEAN', 'OURS')['ci'][0] > 0 for b in B2),
                           R3=d('prmbench', 'RATE_MEAN', 'SUM_MEAN')['ci'][0] > 0,
                           R4=any(d(b, 'RATE_LSML', 'RATE_MEAN')['ci'][0] > 0 for b in B2) and all(d(b, 'RATE_LSML', 'RATE_MEAN')['delta'] > 0 for b in B2))
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

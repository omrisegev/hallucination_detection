"""answer_allocation_v1, as frozen in PROTOCOL.json.   python alloc.py  -> RESULTS.json, run.log"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, rankdata
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'count_decomposition_v1'))
import decompose as D  # noqa: E402
CF, RC, M, S1, K, S8, E = D.CF, D.RC, D.M, D.S1, D.K, D.S8, D.E
REF = json.loads((HERE.parent / 'raw_prm_count_socratic_v1/RESULTS.json').read_text())


def raw_probs(bench, c):
    P, V = [], []
    for p in M.PRMS:
        if bench == 'prmbench':
            Z = np.load(RC.DATA / f'ABL5_SCORES_{p}.npz'); assert np.array_equal(Z['offsets'], c.off)
            P.append(1. - Z['reward']); V.append(Z['native_error_flag'].astype(float))
        else:
            ci = E.load(bench, p); assert list(ci.ids) == list(c.ids)
            P.append(ci.arms['PRMPROB']); V.append((ci.arms['PRMPROB'] > .5).astype(float))
    return np.column_stack(P), np.column_stack(V)


def run(bench):
    c, rank, kh, prev = D.setup(bench); off = c.off; n = np.diff(off)
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids])
    _, ans_eval = K.eval_rows(c, bench)
    keep = c.keep.astype(bool); err = c.err.astype(bool)
    sa = c.keep[off[:-1]].astype(bool) & ans_eval
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); n_err = int(tk[sa].sum())
    P, Vr = raw_probs(bench, c)
    Ssum = np.add.reduceat(P * keep[:, None], off[:-1], axis=0)
    S = Ssum / Ssum[sa].mean(0)
    mean = S.mean(1)
    fused, meta = S8.fit(S[sa], anchor=mean[sa])
    lsml = np.full(len(n), np.nan)
    lsml[sa] = np.sort(mean[sa])[(rankdata(fused, method='ordinal') - 1).astype(int)]
    lsml[~sa] = mean[~sa]                                   # not scored; never enters a metric
    votes = np.add.reduceat(Vr * keep[:, None], off[:-1], axis=0).sum(1)
    k_gap = E.gap_counts(E.answer_z(rank, off), off)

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

    wa = E.per_answer_auc(c.err, rank, off, None); wa[~ans_eval] = np.nan
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    st_of = lambda k: (wa, E.counts_by_answer(c, E.topk_flags(rank, off, k)) * ans_eval[:, None])
    k_ours = np.maximum(1, np.rint(kh)).astype(int); B = total(k_ours)
    B_prev = int(round(prev * int(keep[np.repeat(sa, n)].sum())))
    sig = {'OURS': kh, 'MEAN': mean, 'LSML': lsml, 'VOTES': votes, 'GAP_ALLOC': k_gap.astype(float), 'TRUE_ALLOC': tk.astype(float)}
    ks = {'GAP': k_gap, 'OURS': k_ours}
    for nm in ('MEAN', 'LSML', 'VOTES', 'GAP_ALLOC'):
        ks[nm] = rescale(sig[nm], B, True)
    ks['TRUE_ALLOC'] = rescale(sig['TRUE_ALLOC'], B, False)
    ks['LSML@PREV'] = rescale(lsml, B_prev, True); ks['MEAN@PREV'] = rescale(mean, B_prev, True)
    ks['LSML@PREV105'] = rescale(lsml, int(round(1.05 * B_prev)), True)
    st = {k: st_of(v) for k, v in ks.items()}
    out = {}
    for nm, s in st.items():
        C = s[1].sum(0); tp, fp, tn, fn = C
        o = dict(prmscore=S8.point(c, s)['gap_prmscore'], flags=int(tn + fn), hits=int(tn),
                 flags_over_errors=float((tn + fn) / n_err), f1_err=float(2 * tn / (2 * tn + fp + fn)),
                 f1_valid=float(2 * tp / (2 * tp + fp + fn)))
        if nm in sig:
            o['spearman_signal_true'] = float(spearmanr(sig[nm][sa], tk[sa]).statistic)
        o['spearman_k_true'] = float(spearmanr(ks[nm][sa], tk[sa]).statistic)
        for r in ('GAP', 'OURS', 'MEAN', 'VOTES'):
            if nm != r:
                o[f'minus_{r}'] = S8.boot(c, s, st[r], Wa)['official']
        out[nm] = o
    S1.gate(f'{bench} OURS', out['OURS']['prmscore'], REF[bench]['REPLACE8']['prmscore'])
    S1.gate(f'{bench} GAP', out['GAP']['prmscore'], REF[bench]['GAP']['prmscore'])
    out['_info'] = dict(n_errors=n_err, budget_ours=B, budget_prev=B_prev, prevalence_est=prev,
                        prevalence_true=float(err[keep].mean()), lsml_K=int(meta['K']), lsml_c=np.asarray(meta['c']).tolist(),
                        lsml_degenerate=bool(meta.get('degenerate', False)),
                        spearman_lsml_mean=float(spearmanr(fused, mean[sa]).statistic),
                        spearman_S_true=[float(spearmanr(S[sa, j], tk[sa]).statistic) for j in range(S.shape[1])])
    return out


def main():
    res = {}
    for b in ('prmbench', 'socratic'):
        res[b] = r = run(b)
        print(b, r['_info'])
        for nm, o in r.items():
            if nm == '_info':
                continue
            print(f"{b:9s} {nm:13s} {o['prmscore']:.2f} flags/err {o['flags_over_errors']:.2f} F1e {o['f1_err']:.3f}"
                  + (f"  rho_sig {o['spearman_signal_true']:.3f}" if 'spearman_signal_true' in o else '')
                  + f"  rho_k {o['spearman_k_true']:.3f}"
                  + ''.join(f"  -{x} {o['minus_' + x]['delta']:+.2f}{np.round(o['minus_' + x]['ci'], 2)}" for x in ('OURS', 'GAP', 'MEAN') if 'minus_' + x in o), flush=True)
    ci = lambda b, a, r: res[b][a][f'minus_{r}']
    res['readings'] = dict(
        A1=all(ci(b, 'LSML', 'OURS')['ci'][0] > 0 for b in ('prmbench', 'socratic')),
        A2=any(ci(b, 'LSML', 'MEAN')['ci'][0] > 0 for b in ('prmbench', 'socratic')) and all(ci(b, 'LSML', 'MEAN')['delta'] > 0 for b in ('prmbench', 'socratic')),
        A3=all(ci(b, 'MEAN', 'VOTES')['delta'] > 0 for b in ('prmbench', 'socratic')))
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

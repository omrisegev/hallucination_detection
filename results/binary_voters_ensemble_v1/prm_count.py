"""Post-hoc (Omri, 2026-11-02): the same 8 GAP voters and the same DS-EM / spectral fit as ensemble.py, but the
per-answer error count uses only the 4 PRM voters' estimated sensitivity/specificity (the voters the 8-vote fit
estimated well). Flags = top-k of the 8-voter L-SML ranking, k = max(1, round(sum of PRM-only posteriors)).

    python prm_count.py     # -> PRM_COUNT.json, prm_count.log
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ensemble as M  # noqa: E402
S1, K, S8, E = M.S1, M.K, M.S8, M.E


def main():
    src, c0 = {}, None
    for p in M.PRMS:
        c = E.load('prmbench', p); c0 = c0 or c
        src[f'PRM_{p}'] = E.answer_z(c.arms[K.prm_arm(c)], c.off); src[f'TELE_{p}'] = c.arms['TELE_N16']
    c = c0; off = c.off; names = list(src); _, ans_eval = K.eval_rows(c, 'prmbench')
    V = np.column_stack([np.where(M.gap_flags(c, src[n]), 1., -1.) for n in names]); ia = names.index(M.ANCHOR)
    s_l, _ = S8.fit(V, anchor=V.mean(1))
    tb = np.mean([E.answer_z(s, off) for s in src.values()], axis=0); rank = s_l + 1e-6 * tb
    ds = M.dawid_skene_binary(V, anchor=ia); sp = M.spectral_binary(V, anchor=ia)
    err = c.err.astype(bool); keep_ans = c.keep[off[:-1]].astype(bool)
    true_k = np.add.reduceat(err.astype(int), off[:-1])
    prm = [i for i, n in enumerate(names) if n.startswith('PRM_')]

    def posterior(est, cols, prev):
        psi, eta = np.clip(est['psi'], 1e-4, 1 - 1e-4), np.clip(est['eta'], 1e-4, 1 - 1e-4)
        lo = np.full(len(V), np.log(prev / (1 - prev)))
        for j in cols:
            lo += np.where(V[:, j] > 0, np.log(psi[j] / (1 - eta[j])), np.log((1 - psi[j]) / eta[j]))
        return 1 / (1 + np.exp(-lo))

    F, cnt = {'LSML8 + GAP': M.gap_flags(c, rank), 'true count (ceiling)': E.topk_flags(rank, off, true_k)}, {}
    for tag, est in (('DS-EM', ds), ('spectral', sp)):
        for cols, cname in ((list(range(8)), 'all 8'), (prm, '4 PRMs only')):
            q = posterior(est, cols, float(est['prevalence'])); kh = np.add.reduceat(q, off[:-1])
            a = f'LSML8 + count from {tag}, {cname}'
            F[a] = E.topk_flags(rank, off, np.maximum(1, np.rint(kh)))
            cnt[a] = dict(mean_sum=float(kh[keep_ans].mean()), mae_sum=float(np.abs(kh - true_k)[keep_ans].mean()),
                          spearman=float(spearmanr(kh[keep_ans], true_k[keep_ans]).statistic))
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    wa = E.per_answer_auc(c.err, rank, off, None); wa[~ans_eval] = np.nan
    st = {a: (wa, E.counts_by_answer(c, f) * ans_eval[:, None]) for a, f in F.items()}
    pts = {a: S8.point(c, v)['gap_prmscore'] for a, v in st.items()}
    kn = lambda f: np.add.reduceat(f.astype(int), off[:-1])
    for a, f in F.items():
        cnt.setdefault(a, {}).update(mean_flagged=float(kn(f)[keep_ans].mean()), mae_flagged=float(np.abs(kn(f) - true_k)[keep_ans].mean()))
    con = {f'{a} - LSML8 + GAP': S8.boot(c, st[a], st['LSML8 + GAP'], Wa)['official'] for a in F if 'count from' in a}
    out = dict(true_mean_count=float(true_k[keep_ans].mean()), prevalence=dict(ds=float(ds['prevalence']), spectral=float(sp['prevalence']), true=float(err.mean())),
               prmscore=pts, counts=cnt, contrasts=con)
    (HERE / 'PRM_COUNT.json').write_text(json.dumps(out, indent=1))
    for a in F:
        print(f"{a:44s} PRMScore {pts[a]:.2f}  flagged/answer {cnt[a]['mean_flagged']:.2f}  MAE {cnt[a]['mae_flagged']:.2f}"
              + (f"  spearman {cnt[a]['spearman']:.3f}  diff vs GAP {con[a + ' - LSML8 + GAP']['delta']:+.2f} {np.round(con[a + ' - LSML8 + GAP']['ci'], 2)}" if a in con or a + ' - LSML8 + GAP' in con else ''))
    print('true mean count', round(out['true_mean_count'], 2), out['prevalence'])


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

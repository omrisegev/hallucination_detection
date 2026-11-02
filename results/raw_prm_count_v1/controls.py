"""raw_prm_count_v1 controls, as frozen in PROTOCOL_CONTROLS.json.   python controls.py  -> CONTROLS.json"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import raw_count as RC  # noqa: E402
SC, CC, M, S1, K, S8, E = RC.SC, RC.CC, RC.M, RC.S1, RC.K, RC.S8, RC.E


def main():
    c, names, C8, V = CC.load(); off = c.off; _, ans_eval = K.eval_rows(c, 'prmbench'); n_a = np.diff(off)
    N, Wv = [], []
    for p in M.PRMS:
        Z = np.load(RC.DATA / f'ABL5_SCORES_{p}.npz'); assert np.array_equal(Z['offsets'], off)
        nf = Z['native_error_flag'].astype(bool); N.append(np.where(nf, 1., -1.))
        zp = C8[:, names.index(f'PRM_{p}')]
        Wv.append(np.where(E.topk_flags(zp, off, np.rint(nf.mean() * n_a).astype(int)), 1., -1.))
    N, Wv = np.column_stack(N), np.column_stack(Wv)
    prm = [names.index(f'PRM_{p}') for p in M.PRMS]; tele = [names.index(f'TELE_{p}') for p in M.PRMS]
    ia8 = names.index(M.ANCHOR); ia4 = M.PRMS.index('qwen_prm_72b')
    s_l, _ = S8.fit(V, anchor=V.mean(1)); rank = s_l + 1e-6 * C8.mean(1)
    wa = E.per_answer_auc(c.err, rank, off, None)
    err = c.err.astype(bool); keep = c.keep.astype(bool); ka = c.keep[off[:-1]].astype(bool)
    true_k = np.add.reduceat((err & keep).astype(int), off[:-1])
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    st_of = lambda k: (wa, E.counts_by_answer(c, E.topk_flags(rank, off, k)) * ans_eval[:, None])
    gap = st_of(E.gap_counts(E.answer_z(rank, off), off))
    S1.gate('GAP', S8.point(c, gap)['gap_prmscore'], SC.REF['prmscore']['LSML8 + GAP'])
    sets = {'SPEC8': (V, ia8), 'SPEC12': (np.column_stack([N, V]), ia4),
            'REPLACE8': (np.column_stack([N, V[:, tele]]), ia4),
            'DOUBLE_WITHIN12': (np.column_stack([Wv, V]), ia4),
            'DOUBLE_GAP12': (np.column_stack([V[:, prm], V]), prm.index(ia8))}
    st, out = {}, {}
    for n, (X, a) in sets.items():
        sp = M.spectral_binary(X, anchor=a); p = SC.posterior(X, sp['psi'], sp['eta'], float(sp['prevalence']))
        kh = np.add.reduceat(p, off[:-1]); k = np.maximum(1, np.rint(kh)); st[n] = st_of(k)
        kf = np.add.reduceat(E.topk_flags(rank, off, k).astype(int), off[:-1])
        out[n] = dict(prmscore=S8.point(c, st[n])['gap_prmscore'], prevalence=float(sp['prevalence']), mean_flags=float(kf[ka].mean()),
                      count_mae=float(np.abs(kf - true_k)[ka].mean()), spearman_sum_true=float(spearmanr(kh[ka], true_k[ka]).statistic),
                      minus_GAP=S8.boot(c, st[n], gap, Wa)['official'])
    S1.gate('SPEC12 reproduces', out['SPEC12']['prmscore'], json.loads((HERE / 'RESULTS.json').read_text())['arms']['SPEC12 + PCC']['prmscore'])
    for n in out:
        out[n]['minus_SPEC8'] = S8.boot(c, st[n], st['SPEC8'], Wa)['official']
        out[n]['minus_SPEC12'] = S8.boot(c, st[n], st['SPEC12'], Wa)['official']
        o = out[n]; print(f"{n:16s} PRMScore {o['prmscore']:.2f} vs GAP {o['minus_GAP']['delta']:+.2f} {np.round(o['minus_GAP']['ci'], 2)} "
                          f"vs SPEC12 {o['minus_SPEC12']['delta']:+.2f} {np.round(o['minus_SPEC12']['ci'], 2)} prev {o['prevalence']:.3f} "
                          f"flags {o['mean_flags']:.2f} rho {o['spearman_sum_true']:.3f}")
    read = dict(D1=out['REPLACE8']['minus_GAP']['ci'][0] > 0, D2=out['DOUBLE_WITHIN12']['minus_SPEC12']['ci'][1] < 0,
                D3=out['DOUBLE_GAP12']['minus_SPEC8']['ci'][0] > 0)
    (HERE / 'CONTROLS.json').write_text(json.dumps(dict(gap=S8.point(c, gap)['gap_prmscore'], arms=out, readings=read, parity=S1.PAR), indent=1))
    print(json.dumps(read))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

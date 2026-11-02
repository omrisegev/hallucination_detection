"""raw_prm_count_v1 (stage A), as frozen in PROTOCOL.json: per-answer count from the PRMs' native (global-threshold)
error votes, top-k of the unchanged L-SML 8-vote ranking.

    python raw_count.py     # -> RESULTS.json, run.log
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'spectral_count_v1'))
import spec_count as SC  # noqa: E402
CC, M, S1, K, S8, E = SC.CC, SC.M, SC.S1, SC.K, SC.S8, SC.E
DATA = Path('/Users/osegev/Desktop/hd_collection_data/prmbench')


def main():
    c, names, C8, V = CC.load(); off = c.off; _, ans_eval = K.eval_rows(c, 'prmbench')
    N = []
    for p in M.PRMS:
        Z = np.load(DATA / f'ABL5_SCORES_{p}.npz')
        assert np.array_equal(Z['offsets'], off) and list(Z['row_ids'].astype(str)) == list(c.ids)
        N.append(np.where(Z['native_error_flag'], 1., -1.))
    N = np.column_stack(N); ia = M.PRMS.index('qwen_prm_72b')
    s_l, _ = S8.fit(V, anchor=V.mean(1)); rank = s_l + 1e-6 * C8.mean(1)
    wa = E.per_answer_auc(c.err, rank, off, None)
    err = c.err.astype(bool); keep = c.keep.astype(bool); ka = c.keep[off[:-1]].astype(bool)
    true_k = np.add.reduceat((err & keep).astype(int), off[:-1])
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    st_of = lambda k: (wa, E.counts_by_answer(c, E.topk_flags(rank, off, k)) * ans_eval[:, None])
    gap = (wa, E.counts_by_answer(c, M.gap_flags(c, rank)) * ans_eval[:, None])
    S1.gate('GAP', S8.point(c, gap)['gap_prmscore'], SC.REF['prmscore']['LSML8 + GAP'])
    sp8 = M.spectral_binary(V, anchor=names.index(M.ANCHOR))
    p8 = SC.posterior(V, sp8['psi'], sp8['eta'], float(sp8['prevalence']))
    st8 = st_of(np.maximum(1, np.rint(np.add.reduceat(p8, off[:-1]))))
    S1.gate('SPEC8 + PCC', S8.point(c, st8)['gap_prmscore'], SC.REF['prmscore']['LSML8 + count from spectral, all 8'])

    sp4 = M.spectral_binary(N, anchor=ia); ds4 = M.dawid_skene_binary(N, anchor=ia)
    V12 = np.column_stack([N, V]); sp12 = M.spectral_binary(V12, anchor=ia)
    P = {'SPEC4_NATIVE': (SC.posterior(N, sp4['psi'], sp4['eta'], float(sp4['prevalence'])), sp4),
         'DS4_NATIVE': (SC.posterior(N, ds4['psi'], ds4['eta'], float(ds4['prevalence'])), ds4),
         'SPEC12': (SC.posterior(V12, sp12['psi'], sp12['eta'], float(sp12['prevalence'])), sp12)}
    tr_sens = [float((N[:, j] > 0)[err].mean()) for j in range(4)]; tr_spec = [float((N[:, j] < 0)[~err].mean()) for j in range(4)]
    res = dict(gap=S8.point(c, gap)['gap_prmscore'], spec8_pcc=S8.point(c, st8)['gap_prmscore'], ceiling=SC.REF['prmscore']['true count (ceiling)'],
               true_mean_count=float(true_k[ka].mean()), native_truth=dict(sens=tr_sens, spec=tr_spec, prevalence=float(err.mean())), arms={})

    def add(name, k, p=None, est=None):
        st = st_of(k); kf = np.add.reduceat(E.topk_flags(rank, off, k).astype(int), off[:-1])
        o = dict(prmscore=S8.point(c, st)['gap_prmscore'], minus_GAP=S8.boot(c, st, gap, Wa)['official'],
                 minus_SPEC8_PCC=S8.boot(c, st, st8, Wa)['official'], mean_flags=float(kf[ka].mean()),
                 count_mae=float(np.abs(kf - true_k)[ka].mean()), spearman_k_true=float(spearmanr(kf[ka], true_k[ka]).statistic))
        if p is not None:
            kh = np.add.reduceat(p, off[:-1])
            o['spearman_sum_true'] = float(spearmanr(kh[ka], true_k[ka]).statistic)
            o['calibration'], _ = CC.calibration(c, p)
        if est is not None:
            o['estimates'] = dict(prevalence=float(est['prevalence']), sens=np.asarray(est['psi'])[:4].tolist(), spec=np.asarray(est['eta'])[:4].tolist())
        res['arms'][name] = o
        print(f"{name:28s} PRMScore {o['prmscore']:.2f}  vs GAP {o['minus_GAP']['delta']:+.2f} {np.round(o['minus_GAP']['ci'], 2)}  "
              f"vs SPEC8 {o['minus_SPEC8_PCC']['delta']:+.2f} {np.round(o['minus_SPEC8_PCC']['ci'], 2)}  flags {o['mean_flags']:.2f}  "
              f"MAE {o['count_mae']:.2f}  rho_k {o['spearman_k_true']:.3f}" + (f"  rho_sum {o['spearman_sum_true']:.3f}" if p is not None else ''), flush=True)

    for n, (p, est) in P.items():
        add(n + ' + PCC', np.maximum(1, np.rint(np.add.reduceat(p, off[:-1]))), p, est)
    ks, _ = SC.counts(c, P['SPEC4_NATIVE'][0], np.ones(len(off) - 1, bool))
    for cv in ('PB_MODE', 'EPRM_GLOBAL_MIN1'):
        add(f'SPEC4_NATIVE + {cv}', ks[cv])
    add('MAJ_NATIVE', np.maximum(1, np.add.reduceat(((N > 0).sum(1) >= 2).astype(int), off[:-1])))
    a = res['arms']['SPEC4_NATIVE + PCC']
    res['readings'] = dict(A1=a['minus_SPEC8_PCC']['ci'][0] > 0, A2=a['minus_GAP']['ci'][0] > 0, A3=a['spearman_sum_true'] > .156)
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1))
    print('native truth', np.round(tr_sens, 3), np.round(tr_spec, 3), 'spectral', np.round(sp4['psi'], 3), np.round(sp4['eta'], 3), 'prev', round(float(sp4['prevalence']), 3))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

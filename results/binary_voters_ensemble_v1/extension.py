"""Post-hoc extension (Omri, 2026-11-02; not in PROTOCOL.json): (a) fuse the 8 sources continuously, without GAP
before fusion; (b) L-SML over all 52 signals (4 PRMs + 4 x 16 channels); (c) does the DS-EM posterior give a usable
per-answer error count? Same data and helpers as ensemble.py.

    python extension.py     # -> EXTENSION.json, ext.log
"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ensemble as M  # noqa: E402
S1, K, S8, E = M.S1, M.K, M.S8, M.E


def main():
    src, chans, c0 = {}, [], None
    for p in M.PRMS:
        c = E.load('prmbench', p); c0 = c0 or c
        zp = E.answer_z(c.arms[K.prm_arm(c)], c.off)
        src[f'PRM_{p}'] = zp; src[f'TELE_{p}'] = c.arms['TELE_N16']
        Z = E.channels(c, 'N16'); chans.append(np.column_stack([E.answer_z(Z[:, j], c.off) for j in range(Z.shape[1])]))
    c = c0; _, ans_eval = K.eval_rows(c, 'prmbench'); names = list(src)
    C8 = np.column_stack([E.answer_z(src[n], c.off) for n in names])
    P4 = C8[:, [i for i, n in enumerate(names) if n.startswith('PRM_')]]
    C52 = np.column_stack([P4] + chans)
    V = np.column_stack([np.where(M.gap_flags(c, src[n]), 1., -1.) for n in names])

    arms = {}
    arms['LSML8_bin'], _ = S8.fit(V, anchor=V.mean(1))
    arms['MAJ8_bin'] = V.sum(1)
    arms['LSML8_cont'], d8 = S8.fit(C8, anchor=C8.mean(1))
    arms['MEAN8_cont'] = C8.mean(1)
    arms['LSML52'], d52 = S8.fit(C52, anchor=C52.mean(1))
    arms['MEAN52'] = C52.mean(1)
    arms['LSML52_PRMgroup'], d52g = S8.fit(C52, anchor=C52.mean(1),  # PRMs as one forced group, channels free? not supported -> skip if error
                                           ) if False else (None, None)
    arms = {k: v for k, v in arms.items() if v is not None}
    st = {a: S8.stats(c, s, ans_eval) for a, s in arms.items()}
    pts = {a: S8.point(c, v) for a, v in st.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    con = {f'{a} - {b}': S8.boot(c, st[a], st[b], Wa)['official'] for a, b in
           [('LSML8_cont', 'LSML8_bin'), ('LSML8_cont', 'MAJ8_bin'), ('LSML8_cont', 'MEAN8_cont'),
            ('LSML52', 'LSML8_cont'), ('LSML52', 'MAJ8_bin'), ('LSML52', 'MEAN52')]}
    g52 = np.asarray(d52['c'], int)
    groups52 = {int(g): [('PRM_' + M.PRMS[j]) if j < 4 else f'{M.PRMS[(j - 4) // 16]}:ch{(j - 4) % 16}'
                         for j in np.flatnonzero(g52 == g)] for g in np.unique(g52)}

    # (c) counts: DS-EM on binary votes (8 and the 4 PRMs alone); expected count = sum of step posteriors per answer
    err = c.err.astype(bool); n_ans = len(c.ids); keep_ans = c.keep[c.off[:-1]].astype(bool)
    true_k = np.add.reduceat(err.astype(int), c.off[:-1])
    cnt = {}
    for tag, cols in (('DS8', list(range(8))), ('DS4_PRM', [i for i, n in enumerate(names) if n.startswith('PRM_')]),
                      ('DS4_TELE', [i for i, n in enumerate(names) if n.startswith('TELE_')])):
        ds = M.dawid_skene_binary(V[:, cols], anchor=0)
        q = 1 / (1 + np.exp(-ds['logodds']))
        kh = np.add.reduceat(q, c.off[:-1])
        tr = [(np.mean(((V[:, j] > 0) & err).sum() / err.sum()), np.mean(((V[:, j] < 0) & ~err).sum() / (~err).sum())) for j in cols]
        cnt[tag] = dict(prevalence_est=float(ds['prevalence']), prevalence_true=float(err.mean()),
                        max_abs_err_sens=float(max(abs(ds['psi'][i] - tr[i][0]) for i in range(len(cols)))),
                        max_abs_err_spec=float(max(abs(ds['eta'][i] - tr[i][1]) for i in range(len(cols)))),
                        mean_count_est=float(kh[keep_ans].mean()), mean_count_true=float(true_k[keep_ans].mean()),
                        count_mae_noncontrol=float(np.abs(np.rint(kh) - true_k)[keep_ans].mean()),
                        count_spearman=float(np.corrcoef(np.argsort(np.argsort(kh[keep_ans])), np.argsort(np.argsort(true_k[keep_ans])))[0, 1]))
    gk = E.gap_counts(E.answer_z(arms['MAJ8_bin'], c.off), c.off)
    cnt['GAP_on_MAJ8'] = dict(count_mae_noncontrol=float(np.abs(gk - true_k)[keep_ans].mean()), mean_count_est=float(gk[keep_ans].mean()))
    cnt['K2_constant'] = dict(count_mae_noncontrol=float(np.abs(2 - true_k)[keep_ans].mean()))

    out = dict(points=pts, contrasts=con, lsml8_cont=dict(K=int(d8['K']), groups=[int(g) for g in d8['c']]),
               lsml52=dict(K=int(d52['K']), groups=groups52), counts=cnt)
    (HERE / 'EXTENSION.json').write_text(json.dumps(out, indent=1))
    for a, v in pts.items():
        print(f"{a:14s} PRMScore {v['gap_prmscore']:.2f} within-AUC {v['within_auc']:.3f}")
    print(json.dumps(dict(contrasts=con, lsml8_cont=out['lsml8_cont'], lsml52_K=out['lsml52']['K'],
                          lsml52_group_sizes={g: len(m) for g, m in groups52.items()}, counts=cnt), indent=1))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

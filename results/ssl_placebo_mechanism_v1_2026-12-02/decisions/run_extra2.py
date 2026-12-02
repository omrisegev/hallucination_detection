"""Second follow-up, PB DEV ONLY: can 're-weighting + a step-0 penalty' reproduce the real-table gain without a table?

  E. Step-0 penalty (sized label-free so that the number of first flags at step 0 equals the real arm's 144) added to
     (1) the original score, (2) real-arm weights on the UNcorrected RankGauss, (3) each placebo arm's score.
  F. Sensitivity of the step-0 penalty on the original score to its size (descriptive only, nothing is selected).
  G. Gold-step and length breakdown of the step-0 penalty arm and of 'real weights on uncorrected RankGauss'.
Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/decisions/run_extra2.py
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import dlib as X
import run_decisions as RD
import run_extra as RE

L, G, R = X.L, X.G, X.R


def step0_matched(B, s, target0, grid=np.round(np.arange(-1, 2.0001, .01), 2)):
    """Smallest |penalty| (score SD units) whose first-flag count at step 0 is closest to target0 (label-free)."""
    sd = s.std()
    p0 = (B.pos == 0).astype(float)
    best = None
    for d0 in sorted(grid, key=abs):
        _, f, _ = X.matched(B, s - d0 * sd * p0)
        h0 = RE.ff_hist(L.pb_predict(f, B.off))[0]
        if best is None or abs(h0 - target0) < best[0]:
            best = (abs(h0 - target0), float(d0), f)
    return best[1], best[2]


def main():
    B = X.load_dev('processbench')
    X.reproduce_syncal(B)
    S = X.Scorer(B)
    assert round(S.syn['F1'], 3) == RD.PARITY['syncal']
    pred0 = L.pb_predict(B.syn, B.off)
    with TemporaryDirectory(dir=X.TMP, prefix='dec-extra2-') as tmp:
        _, tr = X.Pos.load_transforms(X.BUNDLE / 'code.zip', Path(tmp))
        real = {name: tr.pos_table(B.raw[:, j], B.pool) for name, j in X.COLS.items()}
        arms = RD.build_arms(B, tr, real)
    a = arms['real_table']
    assert np.abs(a['H'].s - B.fz['score_corrected']).max() < 1e-9
    sc_real = S.score(flags=a['flags'])
    assert round(sc_real['F1'], 3) == RD.PARITY['real']
    pred_real = L.pb_predict(a['flags'], B.off)
    _, set_real = X.decompose(B, pred0, pred_real)
    target0 = RE.ff_hist(pred_real)[0]
    out = dict(scope='PB dev only; penalties sized label-free to the real arm first-flag count at step 0',
               target_step0_first_flags=target0, E={}, F={}, G={})
    bases = dict(original=B.s_syn, real_weights_uncorrected_rg=B.x2_syn @ a['H'].w2,
                 **{n: v['H'].s for n, v in arms.items()})
    for name, s in bases.items():
        d0, f = step0_matched(B, s, target0)
        row, sc = RD.control_row(B, S, pred0, f, set_real, dict(delta0_sd=d0, first_flag_hist=RE.ff_hist(L.pb_predict(f, B.off))))
        row['vs_real_arm'] = S.diff(sc, sc_real)
        row['hybrid'] = X.hybrid_split(S, pred0, L.pb_predict(f, B.off))
        out['E'][f'{name}+step0_penalty'] = row
        print(f"E {name:30s}+step0 d0 {d0:+.2f} F1 {row['F1']:.3f} d {row['vs_syncal']['delta']:+.3f} "
              f"{np.round(row['vs_syncal']['ci'], 2)} a {row['hybrid']['a_status']['delta']:+.2f} "
              f"b {row['hybrid']['b_moved']['delta']:+.2f} {np.round(row['hybrid']['b_moved']['ci'], 2)} "
              f"vsReal {row['vs_real_arm']['delta']:+.2f} {np.round(row['vs_real_arm']['ci'], 2)} "
              f"resc J {row['overlap_real']['rescued']['jaccard']:.2f} lost J {row['overlap_real']['lost']['jaccard']:.2f}",
              flush=True)
    sd = B.s_syn.std()
    p0 = (B.pos == 0).astype(float)
    for d0 in (0.1, 0.2, 0.3, 0.31, 0.4, 0.5, 0.75, 1.0):
        _, f, _ = X.matched(B, B.s_syn - d0 * sd * p0)
        p = L.pb_predict(f, B.off)
        sc = S.score(flags=f)
        out['F'][str(d0)] = dict(delta=sc['F1'] - S.syn['F1'], first_flags_step0=RE.ff_hist(p)[0],
                                 hybrid=X.hybrid_split(S, pred0, p))
        print(f"F step0 penalty {d0:4.2f} d {sc['F1'] - S.syn['F1']:+.3f} step0 flags {RE.ff_hist(p)[0]} "
              f"a {out['F'][str(d0)]['hybrid']['a_status']['delta']:+.2f} b {out['F'][str(d0)]['hybrid']['b_moved']['delta']:+.2f}",
              flush=True)
    for name, s in (('original+step0_penalty', B.s_syn - out['E']['original+step0_penalty']['delta0_sd'] * sd * p0),
                    ('real_weights_uncorrected_rg', bases['real_weights_uncorrected_rg'])):
        _, f, _ = X.matched(B, s)
        dec, _ = X.decompose(B, pred0, L.pb_predict(f, B.off))
        out['G'][name] = dict(by_gold_step=dec['by_gold_step'], by_length=dec['by_length'], per_subset=dec['per_subset'],
                              error_transitions=dec['error_transitions'], status_changes=dec['status_changes'],
                              moved_both_open=dec['moved_both_open'])
        print('G', name, {g: (v['rescued_a'] + v['rescued_b'], v['lost_a'] + v['lost_b']) for g, v in dec['by_gold_step'].items()},
              flush=True)
    RD.save('pb_dev_extra2.json', out)


if __name__ == '__main__':
    main()

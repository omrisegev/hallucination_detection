"""Follow-ups to run_decisions.py, PB DEV ONLY.

  A. Paired bootstrap of the real-table arm minus each placebo arm: total, (a) status part, (b) moved part.
  B. Shared vs arm-specific decisions: contribution of the answers where a placebo arm made the SAME change as the
     real-table arm, and of the rest (per-answer exact attribution from dlib.decompose; label-using).
  C. Step-0 / step-0-and-1 penalties on the original global score, sized label-free so that the number of first
     flags at step 0 (and 1) equals the real-table arm's; plus first-flag histograms of every position control.
  D. Real-table arm with the three corrected columns' re-ranking undone at steps 0-1 only (RankGauss values of
     columns 2, 11, 12 at positions 0-1 taken from the uncorrected matrix), and the converse (only at steps 0-1).
Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/decisions/run_extra.py
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import dlib as X
import run_decisions as RD

OUT = Path(__file__).resolve().parent
L, G, R = X.L, X.G, X.R


def boot_parts(S, pred0, pred1):
    both = (pred0 >= 0) & (pred1 >= 0)
    Ha = pred1.copy(); Ha[both] = pred0[both]
    Hb = pred0.copy(); Hb[both] = pred1[both]
    f = {k: S.score(pred=p)['_boot']['F1'] for k, p in (('S', pred0), ('A', pred1), ('Ha', Ha), ('Hb', Hb))}
    return dict(total=f['A'] - f['S'], a=.5 * ((f['Ha'] - f['S']) + (f['A'] - f['Hb'])),
                b=.5 * ((f['A'] - f['Ha']) + (f['Hb'] - f['S'])))


def ci(v):
    return dict(delta=float(v[0]), ci=L.ci(v), share_le_0=float(np.mean(v[1:] <= 0)))


def ff_hist(pred):
    return np.bincount(np.minimum(pred[pred >= 0], 9), minlength=10).tolist()


def main():
    B = X.load_dev('processbench')
    X.reproduce_syncal(B)
    S = X.Scorer(B)
    assert round(S.syn['F1'], 3) == RD.PARITY['syncal']
    pred0 = L.pb_predict(B.syn, B.off)
    out = dict(scope='PB dev only; label-using: every F1, rescued/lost and contribution; label-free: delta choices')
    with TemporaryDirectory(dir=X.TMP, prefix='dec-extra-') as tmp:
        _, tr = X.Pos.load_transforms(X.BUNDLE / 'code.zip', Path(tmp))
        real = {name: tr.pos_table(B.raw[:, j], B.pool) for name, j in X.COLS.items()}
        arms = RD.build_arms(B, tr, real)
        m_real = R.center(B.raw, B.pool, real, tr)
    a = arms['real_table']
    assert np.abs(a['H'].s - B.fz['score_corrected']).max() < 1e-9
    preds = {n: L.pb_predict(v['flags'], B.off) for n, v in arms.items()}
    sc_real = S.score(flags=a['flags'])
    assert round(sc_real['F1'], 3) == RD.PARITY['real']

    # A. paired real-minus-placebo
    parts = {n: boot_parts(S, pred0, p) for n, p in preds.items()}
    out['A_real_minus_arm'] = {n: {k: ci(parts['real_table'][k] - parts[n][k]) for k in ('total', 'a', 'b')}
                               for n in preds if n != 'real_table'}
    out['A_parts'] = {n: {k: ci(v[k]) for k in ('total', 'a', 'b')} for n, v in parts.items()}

    # B. shared vs specific
    dec_real, set_real = X.decompose(B, pred0, preds['real_table'])
    cr = set_real['contrib']
    out['B_shared'] = {}
    for n, p in preds.items():
        if n == 'real_table':
            continue
        dec_x, set_x = X.decompose(B, pred0, p)
        cx = set_x['contrib']
        ch_r, ch_x = preds['real_table'] != pred0, p != pred0
        same = ch_r & ch_x & (p == preds['real_table'])
        out['B_shared'][n] = dict(
            n_real_changed=int(ch_r.sum()), n_arm_changed=int(ch_x.sum()), n_same_change=int(same.sum()),
            real_points_on_same=float(cr[same].sum()), real_points_elsewhere=float(cr[~same].sum()),
            arm_points_on_same=float(cx[same].sum()), arm_points_elsewhere=float(cx[~same].sum()),
            real_total=float(cr.sum()), arm_total=float(cx.sum()),
            real_rescued_on_same=int((set_real['rescued'] & same).sum()),
            real_lost_on_same=int((set_real['lost'] & same).sum()),
            real_rescued_elsewhere=int((set_real['rescued'] & ~same).sum()),
            real_lost_elsewhere=int((set_real['lost'] & ~same).sum()))
        # hybrid: SynCal plus only the shared changes (count not matched; descriptive)
        hyb = pred0.copy(); hyb[same] = p[same]
        out['B_shared'][n]['syncal_plus_shared_changes'] = dict(
            vs_syncal=ci(S.score(pred=hyb)['_boot']['F1'] - S.syn['_boot']['F1']), opened=int((hyb >= 0).sum()))

    # C. step-0 / step-0-1 penalties on the original score, sized to the real arm's first-flag counts (label-free)
    sd = B.s_syn.std()
    target = ff_hist(preds['real_table'])
    out['C_first_flag_hist'] = dict(syncal=ff_hist(pred0), **{n: ff_hist(p) for n, p in preds.items()})
    p0 = (B.pos == 0).astype(float)
    p1 = (B.pos == 1).astype(float)
    best = None
    for d0 in np.round(np.arange(0, 2.0001, .01), 2):
        _, f, _ = X.matched(B, B.s_syn - d0 * sd * p0)
        h = ff_hist(L.pb_predict(f, B.off))
        gap_ = abs(h[0] - target[0])
        if best is None or gap_ < best[0]:
            best = (gap_, float(d0), f)
    _, d0, f = best
    row, _ = RD.control_row(B, S, pred0, f, set_real, dict(delta0_sd=d0, first_flag_hist=ff_hist(L.pb_predict(f, B.off)),
                                                           target_hist=target))
    out['C_step0_penalty'] = row
    best = None
    for d0 in np.round(np.arange(0, 1.5001, .05), 2):
        for d1 in np.round(np.arange(-.5, 1.0001, .05), 2):
            _, f, _ = X.matched(B, B.s_syn - sd * (d0 * p0 + d1 * p1))
            h = ff_hist(L.pb_predict(f, B.off))
            gap_ = abs(h[0] - target[0]) + abs(h[1] - target[1])
            if best is None or gap_ < best[0]:
                best = (gap_, float(d0), float(d1), f)
    _, d0, d1, f = best
    row, _ = RD.control_row(B, S, pred0, f, set_real, dict(delta0_sd=d0, delta1_sd=d1,
                                                           first_flag_hist=ff_hist(L.pb_predict(f, B.off)),
                                                           target_hist=target))
    out['C_step01_penalty'] = row

    # D. where along the answer does the real arm's re-ranking matter? undo it at steps 0-1, or keep it only there
    H = a['H']
    rg_orig_cols = B.x2_syn                     # RankGauss of the uncorrected dev matrix (same reference pool)
    early = B.pos <= 1
    cols = list(X.COLS.values())
    for name, mask in (('real_rerank_undone_at_steps01', early), ('real_rerank_only_at_steps01', ~early)):
        x2 = H.x2.copy()
        x2[np.ix_(mask, cols)] = rg_orig_cols[np.ix_(mask, cols)]
        s = x2 @ H.w2                           # same real-arm weights, re-ranking removed where mask
        tau, f, info = X.matched(B, s)
        row, _ = RD.control_row(B, S, pred0, f, set_real, dict(transfer=info, first_flag_hist=ff_hist(L.pb_predict(f, B.off))))
        row['vs_real_arm'] = S.diff(S.score(flags=f), sc_real)
        out[f'D_{name}'] = row
    # and: SynCal weights applied to the corrected RankGauss (re-ranking without re-weighting); real weights applied
    # to the uncorrected RankGauss (re-weighting without re-ranking)
    for name, s in (('syncal_weights_on_corrected_rg', H.x2 @ B.w_syn), ('real_weights_on_uncorrected_rg', B.x2_syn @ H.w2)):
        tau, f, info = X.matched(B, s)
        row, _ = RD.control_row(B, S, pred0, f, set_real, dict(transfer=info, first_flag_hist=ff_hist(L.pb_predict(f, B.off))))
        row['vs_real_arm'] = S.diff(S.score(flags=f), sc_real)
        out[f'D_{name}'] = row

    for k, v in out.items():
        if k.startswith('A_real'):
            for n, r in v.items():
                print(f"A real-{n:20s} total {r['total']['delta']:+.2f} {np.round(r['total']['ci'], 2)} "
                      f"a {r['a']['delta']:+.2f} {np.round(r['a']['ci'], 2)} b {r['b']['delta']:+.2f} {np.round(r['b']['ci'], 2)}")
        elif k == 'B_shared':
            for n, r in v.items():
                print(f"B {n:20s} same {r['n_same_change']}/{r['n_real_changed']}|{r['n_arm_changed']} real pts same "
                      f"{r['real_points_on_same']:+.2f} else {r['real_points_elsewhere']:+.2f} | arm pts same "
                      f"{r['arm_points_on_same']:+.2f} else {r['arm_points_elsewhere']:+.2f} | resc same/else "
                      f"{r['real_rescued_on_same']}/{r['real_rescued_elsewhere']} lost same/else "
                      f"{r['real_lost_on_same']}/{r['real_lost_elsewhere']} | SynCal+shared "
                      f"{r['syncal_plus_shared_changes']['vs_syncal']['delta']:+.2f} "
                      f"{np.round(r['syncal_plus_shared_changes']['vs_syncal']['ci'], 2)}")
        elif k.startswith('C_step') or k.startswith('D_'):
            print(f"{k:40s} d {v['vs_syncal']['delta']:+.3f} {np.round(v['vs_syncal']['ci'], 2)} a {v['a_part']:+.2f} "
                  f"b {v['b_part']:+.2f} r/l {v['rescued']}/{v['lost']} hist {v.get('first_flag_hist')} "
                  + (f"vsReal {v['vs_real_arm']['delta']:+.2f} {np.round(v['vs_real_arm']['ci'], 2)}" if 'vs_real_arm' in v else '')
                  + (f" d0 {v.get('delta0_sd')} d1 {v.get('delta1_sd')}" if k.startswith('C_') else ''))
    print('first-flag hist', out['C_first_flag_hist'])
    RD.save('pb_dev_extra.json', out)


if __name__ == '__main__':
    main()

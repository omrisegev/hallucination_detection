"""Decisions-level study of the placebo puzzle. DEV SIDE ONLY (no test array, label or metric is read).

  1. Arms at SynCal's matched count: SynCal, real table, zero table, noise (5 seeds x {zero table, real table}).
     Parity first: SynCal PB dev F1 43.636 from raw, real-table arm 45.874 (scores == FROZEN score_corrected).
  2. Decomposition of each arm's PB F1 change vs SynCal (per answer, per subset, gold step, length; (a) status vs
     (b) first-flag move), plus a metric-level Shapley split with bootstrap CIs.
  3. Overlap of rescued / lost / clean-change sets with the real-table arm (Jaccard, random expectation).
  4. Confound controls at the matched count (length, position, length-residualized, stratified counts, position prior).
  5. Channel contributions (RankGauss x weight, per-arm score SD units) at gold / flagged steps of rescued and lost.
  PRMBench dev briefly.
Label-using numbers: every F1 / PRMScore, rescued / lost, gold-step breakdown and answer AUC. Label-free: thresholds,
opened counts, first-flag positions, length correlations, the beta / gamma choices of the length and position controls.

Run:  .venv/bin/python -B results/ssl_placebo_mechanism_v1_2026-12-02/decisions/run_decisions.py
"""
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import spearmanr

import dlib as X

OUT = Path(__file__).resolve().parent
L, G, R = X.L, X.G, X.R
PARITY = dict(syncal=43.636, real=45.874)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def save(name, obj):
    path = OUT / name
    path.write_text(json.dumps(clean(obj), indent=1, allow_nan=False) + '\n')
    print('wrote', path, flush=True)


def red_team_dev_metrics():
    """Dev metric of every noise arm in part2_placebo.json (dev fields only)."""
    d = json.loads((X.RC / 'part2_placebo.json').read_text())
    out = {}
    for bench, rec in d['benchmarks'].items():
        out[bench] = {f"noise{o['seed']}_{o['kind'].replace('noise_', '')}": o['dev']['metric'] for o in rec['noise']}
        out[bench]['real_table'] = rec['real']['dev']['metric']
        out[bench]['zero_table'] = rec['zero']['dev']['metric']
    return out


def build_arms(B, tr, real):
    zero = {n: {j: 0.0 for j in range(10)} for n in X.COLS}
    specs = [('real_table', B.raw, real), ('zero_table', B.raw, zero)]
    for seed in range(5):
        nr = X.noise_raw(B, seed)
        specs += [(f'noise{seed}_zero_table', nr, zero), (f'noise{seed}_real_table', nr, real)]
    arms = {}
    for name, raw, table in specs:
        H = X.fit_head2(R.center(raw, B.pool, table, tr), B.act, B.off)
        tau, flags, info = X.matched(B, H.s)
        arms[name] = dict(H=H, tau=tau, flags=flags, info=info)
    return arms


def channel_block(B, H, tau_a, idx):
    """Mean per-channel change of the standardized contribution x2_j * w_j / sd(score) at the steps idx."""
    idx = np.asarray(idx, int)
    sd_s, sd_a = B.s_syn.std(), H.s.std()
    ws, wa = B.w_syn / sd_s, H.w2 / sd_a
    xs, xa = B.x2_syn[idx], H.x2[idx]
    d, rew, rer = xa * wa - xs * ws, xs * (wa - ws), (xa - xs) * wa
    ms = (B.s_syn[idx] - G.TAU[B.bench]) / sd_s
    ma = (H.s[idx] - tau_a) / sd_a
    order = np.argsort(-np.abs(d.mean(0)))
    return dict(n_steps=len(idx),
                mean_delta={B.names[j]: float(d[:, j].mean()) for j in range(16)},
                mean_reweight={B.names[j]: float(rew[:, j].mean()) for j in range(16)},
                mean_rerank={B.names[j]: float(rer[:, j].mean()) for j in range(16)},
                top5=[(B.names[j], float(d[:, j].mean())) for j in order[:5]],
                total_delta=float(d.sum(1).mean()), total_reweight=float(rew.sum(1).mean()),
                total_rerank=float(rer.sum(1).mean()),
                delta_tau_sd=float(tau_a / sd_a - G.TAU[B.bench] / sd_s),
                margin_syncal=float(ms.mean()), margin_arm=float(ma.mean()), delta_margin=float((ma - ms).mean()))


def channel_contributions(B, arm, pred0, pred1):
    H, lab, off = arm['H'], B.data.lab, B.off
    err = lab >= 0
    rescued = err & (pred1 == lab) & (pred0 != lab)
    lost = err & (pred0 == lab) & (pred1 != lab)
    st0 = X.pb_state(pred0, lab)
    st1 = X.pb_state(pred1, lab)
    out = dict(all_gap=channel_block(B, H, arm['tau'], np.flatnonzero(B.gap)))
    out['rescued@gold'] = channel_block(B, H, arm['tau'], off[:-1][rescued] + lab[rescued])
    for st in ('closed', 'early', 'late'):
        m = rescued & (st0 == st)
        if m.any():
            out[f'rescued_syncal_{st}@gold'] = channel_block(B, H, arm['tau'], off[:-1][m] + lab[m])
            if st != 'closed':
                out[f'rescued_syncal_{st}@syncal_flag'] = channel_block(B, H, arm['tau'], off[:-1][m] + pred0[m])
    out['lost@gold'] = channel_block(B, H, arm['tau'], off[:-1][lost] + lab[lost])
    for st in ('closed', 'early', 'late'):
        m = lost & (st1 == st)
        if m.any():
            out[f'lost_arm_{st}@gold'] = channel_block(B, H, arm['tau'], off[:-1][m] + lab[m])
            if st != 'closed':
                out[f'lost_arm_{st}@arm_flag'] = channel_block(B, H, arm['tau'], off[:-1][m] + pred1[m])
    return out


def len_buckets(n, min_answers=25):
    """Consecutive exact-length buckets with >= min_answers answers each (label-free)."""
    vals, cnt = np.unique(n, return_counts=True)
    ids, cur, acc = {}, 0, 0
    for v, c in zip(vals, cnt):
        ids[v] = cur
        acc += c
        if acc >= min_answers:
            cur += 1
            acc = 0
    if acc and cur > 0:                       # last partial bucket joins the previous one
        for v in vals:
            if ids[v] == cur:
                ids[v] = cur - 1
    return np.array([ids[v] for v in n])


def residualize(s, step_bucket):
    out = s.copy()
    for b in np.unique(step_bucket):
        m = step_bucket == b
        out[m] = s[m] - s[m].mean()
    return out


def pb_main(tr, rt):
    B = X.load_dev('processbench')
    X.reproduce_syncal(B)
    S = X.Scorer(B)
    assert round(S.syn['F1'], 3) == PARITY['syncal'], S.syn['F1']
    pred0 = L.pb_predict(B.syn, B.off)
    real = {name: tr.pos_table(B.raw[:, j], B.pool) for name, j in X.COLS.items()}
    ref = json.loads((X.BUNDLE / 'frozen/token_level/TABLES.json').read_text())['processbench/dev/T1_pos_median']
    for name in X.COLS:
        exp = {int(k): v for k, v in ref[X.SHORT[name]].items()}
        assert real[name].keys() == exp.keys() and max(abs(real[name][k] - exp[k]) for k in exp) < 1e-10
    arms = build_arms(B, tr, real)
    a = arms['real_table']
    assert np.abs(a['H'].s - B.fz['score_corrected']).max() < 1e-9
    assert np.array_equal(a['flags'], B.fz['corrected_global'].astype(bool))
    parity = dict(syncal_F1=S.syn['F1'], syncal_from_raw=True, real_score_maxabs_vs_frozen=float(
        np.abs(a['H'].s - B.fz['score_corrected']).max()), real_flags_equal_frozen=True)
    print('PB parity: SynCal', round(S.syn['F1'], 4), flush=True)

    res = dict(scope='PB dev only; label-using where stated', parity=parity, n_answers=int(len(B.n)),
               n_error=int((B.data.lab >= 0).sum()), n_clean=int((B.data.lab < 0).sum()),
               len_bins=dict(edges=B.len_edges, names=B.len_names, n_answers=np.bincount(B.lenbin).tolist()),
               syncal=dict(F1=S.syn['F1'], err_acc=S.syn['err_acc'], clean_acc=S.syn['clean_acc'], tau=G.TAU[B.bench],
                           profile=X.label_free_profile(B, B.s_syn, B.syn), answer_auc=X.answer_auc(B, B.s_syn),
                           w2=B.w_syn.tolist()),
               arms={})
    sets = {}
    for name, arm in arms.items():
        pred1 = L.pb_predict(arm['flags'], B.off)
        sc = S.score(flags=arm['flags'])
        if name == 'real_table':
            assert round(sc['F1'], 3) == PARITY['real'], sc['F1']
            print('PB parity: real table', round(sc['F1'], 4), flush=True)
        if name in rt:
            assert abs(sc['F1'] - rt[name]) < 1e-9, (name, sc['F1'], rt[name])
        dec, st = X.decompose(B, pred0, pred1)
        assert abs(dec['delta'] - (sc['F1'] - S.syn['F1'])) < 1e-9
        sets[name] = st
        res['arms'][name] = dict(F1=sc['F1'], err_acc=sc['err_acc'], clean_acc=sc['clean_acc'], tau=arm['tau'],
                                 transfer=arm['info'], vs_syncal=S.vs_syn(sc), hybrid=X.hybrid_split(S, pred0, pred1),
                                 decomposition=dec, w2=arm['H'].w2.tolist(), K=arm['H'].K, groups=arm['H'].groups,
                                 profile=X.label_free_profile(B, arm['H'].s, arm['flags']),
                                 answer_auc=X.answer_auc(B, arm['H'].s),
                                 preds_differ_from_syncal=int((pred1 != pred0).sum()),
                                 preds_differ_from_real=int((pred1 != L.pb_predict(arms['real_table']['flags'], B.off)).sum()))
        v = res['arms'][name]
        print(f"PB {name:22s} F1 {v['F1']:.3f} d {v['vs_syncal']['delta']:+.3f} {np.round(v['vs_syncal']['ci'], 2)} "
              f"resc {dec['rescued']} lost {dec['lost']} a {dec['a_part']:+.2f} b {dec['b_part']:+.2f} "
              f"clean+ {dec['clean_unflagged']} clean- {dec['clean_newly_flagged']}", flush=True)

    # 3. overlap with the real-table arm, and noise-vs-noise as a reference for generic overlap
    err = B.data.lab >= 0
    hit0 = err & (pred0 == B.data.lab)
    open0 = pred0 >= 0
    elig = dict(rescued=int((err & ~hit0).sum()), lost=int(hit0.sum()), unflag=int((~err & open0).sum()),
                newflag=int((~err & ~open0).sum()), changed=len(pred0))
    def overlaps(x, y):
        o = {k: X.jaccard(sets[x][k], sets[y][k], elig[k]) for k in elig}
        cx, cy = sets[x]['changed'], sets[y]['changed']
        p1x = L.pb_predict(arms[x]['flags'], B.off)
        p1y = L.pb_predict(arms[y]['flags'], B.off)
        both = cx & cy
        o['changed_same_new_pred'] = dict(n_changed_both=int(both.sum()), same=int((both & (p1x == p1y)).sum()))
        return o
    res['overlap_with_real'] = {name: overlaps('real_table', name) for name in arms if name != 'real_table'}
    res['overlap_noise_vs_noise'] = {}
    for kind in ('zero_table', 'real_table'):
        for i in range(5):
            for j in range(i + 1, 5):
                res['overlap_noise_vs_noise'][f'noise{i}_{kind}~noise{j}_{kind}'] = overlaps(f'noise{i}_{kind}',
                                                                                            f'noise{j}_{kind}')
    res['overlap_real_vs_zero'] = res['overlap_with_real']['zero_table']
    # answers rescued by the real arm AND by every noise arm of a kind (robust 'generic' rescues)
    for kind in ('zero_table', 'real_table'):
        allr = np.logical_and.reduce([sets[f'noise{i}_{kind}']['rescued'] for i in range(5)])
        alll = np.logical_and.reduce([sets[f'noise{i}_{kind}']['lost'] for i in range(5)])
        res[f'real_and_all5_noise_{kind}'] = dict(rescued=int((allr & sets['real_table']['rescued']).sum()),
                                                  lost=int((alll & sets['real_table']['lost']).sum()))

    # 5. channel contributions for the real arm, the zero arm and two noise arms
    res['channels'] = {name: channel_contributions(B, arms[name], pred0, L.pb_predict(arms[name]['flags'], B.off))
                       for name in ('real_table', 'zero_table', 'noise0_zero_table', 'noise2_zero_table',
                                    'noise0_real_table')}

    # 4. confound controls
    res['controls'] = controls(B, S, pred0, arms, sets)
    return res


def control_row(B, S, pred0, flags, sets_real, extra=None):
    pred = L.pb_predict(flags, B.off)
    sc = S.score(flags=flags)
    dec, st = X.decompose(B, pred0, pred)
    err = B.data.lab >= 0
    hit0 = err & (pred0 == B.data.lab)
    row = dict(F1=sc['F1'], vs_syncal=S.vs_syn(sc), opened=int((pred >= 0).sum()), flagged_steps=int(flags.sum()),
               rescued=dec['rescued'], lost=dec['lost'], a_part=dec['a_part'], b_part=dec['b_part'],
               clean_unflagged=dec['clean_unflagged'], clean_newly_flagged=dec['clean_newly_flagged'],
               per_subset={s: v['contribution_to_mean'] for s, v in dec['per_subset'].items()},
               overlap_real=dict(rescued=X.jaccard(st['rescued'], sets_real['rescued'], int((err & ~hit0).sum())),
                                 lost=X.jaccard(st['lost'], sets_real['lost'], int(hit0.sum()))),
               mean_first_flag=float(pred[pred >= 0].mean()))
    if extra:
        row.update(extra)
    return row, sc


def controls(B, S, pred0, arms, sets):
    out = {}
    k = G.syncal_count(B.bench, B.syn, B.off)
    sr = sets['real_table']
    s_real = arms['real_table']['H'].s
    sd = B.s_syn.std()

    # (0) sanity: the original score under the matched-count rule (instead of the fixed tau)
    tau, flags, info = X.matched(B, B.s_syn)
    out['original_matched_rule'], _ = control_row(B, S, pred0, flags, sr, dict(tau=tau, transfer=info))

    # (i) global score replaced by answer length (constant within the answer) or by step position; jittered ties
    for name, base in (('answer_length', np.repeat(B.n, B.n).astype(float)), ('step_position', B.pos.astype(float)),
                       ('minus_step_position', -B.pos.astype(float))):
        deltas = []
        for seed in range(20):
            rng = np.random.default_rng(7000 + seed)
            jit = np.repeat(rng.random(len(B.n)), B.n) if name == 'answer_length' else rng.random(len(base))
            s = base + 1e-3 * jit
            tau, flags, info = X.matched(B, s)
            assert info['achieved'] == k
            if seed == 0:
                row, _ = control_row(B, S, pred0, flags, sr, dict(transfer=info, jitter_seeds=20))
            deltas.append(S.score(flags=flags)['F1'] - S.syn['F1'])
        row['delta_over_20_jitter_seeds'] = dict(min=float(np.min(deltas)), median=float(np.median(deltas)),
                                                 max=float(np.max(deltas)))
        out[name] = row

    # (ii) answer length regressed out per step (exact-length buckets, >= 25 answers each), original and real arm
    bucket = np.repeat(len_buckets(B.n), B.n)
    for name, s in (('original_minus_length', B.s_syn), ('real_minus_length', s_real)):
        sres = residualize(s, bucket)
        tau, flags, info = X.matched(B, sres)
        amax = G.answer_max(B.gap, sres, B.off)
        out[name], _ = control_row(B, S, pred0, flags, sr, dict(
            transfer=info, n_length_buckets=int(len(np.unique(bucket))),
            spearman_answer_max_vs_length=float(spearmanr(amax, B.n)[0])))
    # (ii') length injected into the original score until its answer-max/length Spearman equals the real arm's
    target = float(spearmanr(G.answer_max(B.gap, s_real, B.off), B.n)[0])
    g = np.log(np.repeat(B.n, B.n).astype(float))
    g = (g - g.mean()) / g.std()
    grid = np.round(np.arange(0, 2.0001, .01), 2)
    rho = [float(spearmanr(G.answer_max(B.gap, B.s_syn + b * sd * g, B.off), B.n)[0]) for b in grid]
    beta = float(grid[int(np.argmin(np.abs(np.array(rho) - target)))])
    tau, flags, info = X.matched(B, B.s_syn + beta * sd * g)
    out['original_plus_length'], _ = control_row(B, S, pred0, flags, sr, dict(
        transfer=info, beta_sd_units=beta, target_spearman=target, achieved_spearman=rho[int(np.argmin(np.abs(np.array(rho) - target)))],
        syncal_spearman=float(spearmanr(G.answer_max(B.gap, B.s_syn, B.off), B.n)[0])))

    # (iii) stratified counts: SynCal's opened count matched inside each length quintile / subset / subset x length
    sub_id = np.searchsorted(np.array(X.SUBSETS), B.data.sub)
    assert np.array_equal(np.array(X.SUBSETS)[sub_id], B.data.sub)
    strata = dict(length_quintile=B.lenbin, subset=sub_id, subset_x_length=sub_id * 10 + B.lenbin)
    out['stratified'] = {}
    for sname, st in strata.items():
        flags0 = X.strat_flags(B, B.s_syn, st)
        out['stratified'][f'original|{sname}'], _ = control_row(B, S, pred0, flags0, sr)
        for name, arm in arms.items():
            flags = X.strat_flags(B, arm['H'].s, st)
            row, sc = control_row(B, S, pred0, flags, sr)
            sc_unstrat = S.score(flags=arm['flags'])
            row['vs_unstratified_arm'] = S.diff(sc, sc_unstrat)
            out['stratified'][f'{name}|{sname}'] = row

    # (iv) position prior on the original score (label-free choices)
    pb = np.minimum(B.pos, 9)
    med = np.array([np.median(B.s_syn[pb == j]) for j in range(10)])
    tau, flags, info = X.matched(B, B.s_syn - med[pb])
    out['original_position_centered'], _ = control_row(B, S, pred0, flags, sr, dict(transfer=info, medians=med.tolist()))
    pred_real = L.pb_predict(arms['real_table']['flags'], B.off)
    target = float(pred_real[pred_real >= 0].mean())
    grid = np.round(np.arange(-1, 1.0001, .01), 2)
    means = []
    for gma in grid:
        _, f, _ = X.matched(B, B.s_syn + gma * sd * pb / 9)
        p = L.pb_predict(f, B.off)
        means.append(float(p[p >= 0].mean()))
    gbest = float(grid[int(np.argmin(np.abs(np.array(means) - target)))])
    tau, flags, info = X.matched(B, B.s_syn + gbest * sd * pb / 9)
    out['original_plus_position_trend'], _ = control_row(B, S, pred0, flags, sr, dict(
        transfer=info, gamma_sd_units=gbest, target_mean_first_flag=target, syncal_mean_first_flag=float(pred0[pred0 >= 0].mean())))
    # the real arm's own position profile transplanted: per-bucket median of (z_real - z_syn) added to the original
    zr, zs = (s_real - s_real.mean()) / s_real.std(), (B.s_syn - B.s_syn.mean()) / sd
    shift = np.array([np.median((zr - zs)[pb == j]) for j in range(10)])
    tau, flags, info = X.matched(B, B.s_syn + sd * shift[pb])
    out['original_plus_real_position_shift'], _ = control_row(B, S, pred0, flags, sr, dict(transfer=info,
                                                                                         shift_sd_units=shift.tolist()))
    for name, row in out.items():
        if name == 'stratified':
            for sn, r in row.items():
                print(f"PB control {sn:40s} F1 {r['F1']:.3f} d {r['vs_syncal']['delta']:+.3f} "
                      f"{np.round(r['vs_syncal']['ci'], 2)} resc {r['rescued']} lost {r['lost']}", flush=True)
        else:
            print(f"PB control {name:40s} F1 {row['F1']:.3f} d {row['vs_syncal']['delta']:+.3f} "
                  f"{np.round(row['vs_syncal']['ci'], 2)} resc {row['rescued']} lost {row['lost']}", flush=True)
    return out


def prmb_main(tr, rt):
    B = X.load_dev('prmbench')
    X.reproduce_syncal(B)
    S = X.Scorer(B)
    real = {name: tr.pos_table(B.raw[:, j], B.pool) for name, j in X.COLS.items()}
    ref = json.loads((X.BUNDLE / 'frozen/token_level/TABLES.json').read_text())['prmbench/dev/T1_pos_median']
    for name in X.COLS:
        exp = {int(k): v for k, v in ref[X.SHORT[name]].items()}
        assert real[name].keys() == exp.keys() and max(abs(real[name][k] - exp[k]) for k in exp) < 1e-10
    arms = build_arms(B, tr, real)
    assert np.abs(arms['real_table']['H'].s - B.fz['score_corrected']).max() < 1e-9
    assert np.array_equal(arms['real_table']['flags'], B.fz['corrected_global'].astype(bool))
    keep, err = B.data.keep, B.data.err
    f0 = B.syn
    res = dict(scope='PRMB dev only, brief', syncal=dict(PRMScore=S.syn['PRMScore'], TPR_err=S.syn['TPR_err'],
                                                          FPR_err=S.syn['FPR_err']), arms={})
    for name, arm in arms.items():
        f1 = arm['flags']
        sc = S.score(flags=f1)
        if name in rt:
            assert abs(sc['PRMScore'] - rt[name]) < 1e-9, (name, sc['PRMScore'], rt[name])
        added, removed = f1 & ~f0, f0 & ~f1
        res['arms'][name] = dict(PRMScore=sc['PRMScore'], vs_syncal=S.vs_syn(sc), TPR_err=sc['TPR_err'],
                                 FPR_err=sc['FPR_err'], K=arm['H'].K, w2=arm['H'].w2.tolist(),
                                 flags_added=dict(error=int((added & err & keep).sum()), valid=int((added & ~err & keep).sum()),
                                                  not_kept=int((added & ~keep).sum())),
                                 flags_removed=dict(error=int((removed & err & keep).sum()), valid=int((removed & ~err & keep).sum()),
                                                    not_kept=int((removed & ~keep).sum())),
                                 overlap_real=dict(added=X.jaccard(added, arms['real_table']['flags'] & ~f0, int((B.gap & ~f0).sum())),
                                                   removed=X.jaccard(removed, f0 & ~arms['real_table']['flags'], int(f0.sum()))),
                                 length_stratified=S.vs_syn(S.score(flags=X.strat_flags(B, arm['H'].s, B.lenbin))),
                                 spearman_answer_max_vs_length=float(spearmanr(G.answer_max(B.gap, arm['H'].s, B.off), B.n)[0]))
        v = res['arms'][name]
        print(f"PRMB {name:22s} {v['PRMScore']:.3f} d {v['vs_syncal']['delta']:+.3f} {np.round(v['vs_syncal']['ci'], 2)} "
              f"added err/valid {v['flags_added']['error']}/{v['flags_added']['valid']} removed err/valid "
              f"{v['flags_removed']['error']}/{v['flags_removed']['valid']} strat d {v['length_stratified']['delta']:+.3f}",
              flush=True)
    res['syncal']['spearman_answer_max_vs_length'] = float(spearmanr(G.answer_max(B.gap, B.s_syn, B.off), B.n)[0])
    return res


def main():
    t0 = time.time()
    rt = red_team_dev_metrics()
    X.TMP.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=X.TMP, prefix='dec-') as tmp:
        _, tr = X.Pos.load_transforms(X.BUNDLE / 'code.zip', Path(tmp))
        pb = pb_main(tr, rt['processbench'])
        save('pb_dev_decisions.json', pb)
        prmb = prmb_main(tr, rt['prmbench'])
        save('prmb_dev_brief.json', prmb)
    print('done', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()

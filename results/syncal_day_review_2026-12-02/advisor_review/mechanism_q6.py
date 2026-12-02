"""Q6: mechanism checks on PB dev and test, from Step 534's frozen arrays and own labels/metrics/bootstrap.

1. Opening rule: verify flags == gap & (s2 > tau) and that the opened set is the top-k answers by the answer max m.
2. Opening-vs-location decomposition of cg - sf, BOTH orders, with paired group-bootstrap CIs.
3. Step-0 bookkeeping (first flags at step 0, gold at step 0).
4. Length confound: AUC of answer length, Spearman(m, length), raw and length-stratified answer AUC of m.
5. Per-subset deltas with CIs, dev and test, plus dev-vs-test heterogeneity per subset.
"""
import json
import sys

import numpy as np

SCR = ('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
       '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review')
sys.path.insert(0, SCR)
import common as C  # noqa: E402

FZ = json.load(open(C.ROOT + '/results/ssl_corrected_global_score_v1_2026-12-01/FREEZE.json'))
TAU = {side: FZ['benchmarks']['processbench']['sides'][side]['thresholds'] for side in ('dev', 'test')}


def rank_avg(x):
    order = np.argsort(x, kind='mergesort')
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def wauc_parts(s, y, w):
    """Weighted AUC numerator/denominator for every weight row: P(s_err > s_clean) + 0.5 ties.
    s: (n,), y: bool (n,) error=True, w: (D, n) answer weights."""
    order = np.argsort(s, kind='mergesort')
    s_o, y_o, w_o = s[order], y[order], w[:, order]
    wc = w_o * (~y_o)
    we = w_o * y_o
    _, start, counts = np.unique(s_o, return_index=True, return_counts=True)
    cum = np.cumsum(wc, axis=1)
    block_end = start + counts - 1
    c_end = cum[:, block_end]
    c_blk = np.add.reduceat(wc, start, axis=1)
    below = c_end - c_blk + 0.5 * c_blk                     # clean weight strictly below + half ties, per block
    e_blk = np.add.reduceat(we, start, axis=1)
    num = (e_blk * below).sum(axis=1)
    den = we.sum(axis=1) * wc.sum(axis=1)
    return num, den


def auc_rows(s, y, w, strata=None):
    if strata is None:
        num, den = wauc_parts(s, y, w)
        return num / den
    num = np.zeros(w.shape[0])
    den = np.zeros(w.shape[0])
    for st in np.unique(strata):
        m = strata == st
        if y[m].all() or (~y[m]).all():
            continue
        a, b = wauc_parts(s[m], y[m], w[:, m])
        num += a
        den += b
    return num / den


def ci(rows):
    return [float(np.percentile(rows[1:], 2.5)), float(np.percentile(rows[1:], 97.5))]


def summ(rows):
    s = C.summarize(rows)
    return f"{s['delta']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] share<=0 {s['share_le0']:.4f}"


out = {}
per_subset_draws = {}
for side in ('dev', 'test'):
    lab = C.labels('processbench', side)
    fz = np.load(C.FROZEN534.format('processbench', side), allow_pickle=False)
    off, y_lab, sub = lab['off'], lab['lab'], lab['sub']
    n = len(off) - 1
    L = np.diff(off)
    err = y_lab >= 0
    W, gi, G = C.boot_weights(lab['group'])
    wa = W[:, gi]                                            # answer-level weights per draw
    gap = fz['gap'].astype(bool)
    ans = np.repeat(np.arange(n), L)
    rec = dict(n_answers=int(n), n_err=int(err.sum()), gold_at_step0=int((y_lab == 0).sum()))

    # --- 1. opening rule
    m = {}
    for key, sc in (('original', 'score_original'), ('corrected', 'score_corrected')):
        mm = np.full(n, -np.inf)
        np.maximum.at(mm, ans[gap], fz[sc][gap])
        m[key] = mm
    chk = {}
    for arm, sc, key in (('syncal_frozen', 'score_original', 'original'),
                         ('corrected_global', 'score_corrected', 'corrected')):
        tau = TAU[side][arm]
        rebuilt = gap & (fz[sc] > tau)
        opened = m[key] > tau
        k = int(opened.sum())
        topk = np.zeros(n, bool)
        topk[np.argsort(-m[key], kind='mergesort')[:k]] = True
        chk[arm] = dict(flags_equal_gap_and_s_gt_tau=bool(np.array_equal(rebuilt, fz[arm].astype(bool))),
                        opened=k, opened_is_topk_by_answer_max=bool(np.array_equal(opened, topk)))
    rec['opening_rule'] = chk

    # --- 2. decomposition (both orders)
    p = {a: C.first_flag(fz[a].astype(bool), off) for a in ('syncal_frozen', 'corrected_global')}
    p_sf, p_cg = p['syncal_frozen'], p['corrected_global']
    o_sf, o_cg = p_sf >= 0, p_cg >= 0
    H_a = np.where(o_cg, np.where(o_sf, p_sf, p_cg), -1)    # cg's opening, sf's location where both open
    H_b = np.where(o_sf, np.where(o_cg, p_cg, p_sf), -1)    # sf's opening, cg's location where both open
    f = {k: C.pb_f1_boot(v, y_lab, sub, gi, W)[0] for k, v in
         (('sf', p_sf), ('cg', p_cg), ('Ha', H_a), ('Hb', H_b))}
    rec['decomposition'] = {
        'total cg-sf': summ(f['cg'] - f['sf']),
        'order A: opening (Ha-sf)': summ(f['Ha'] - f['sf']),
        'order A: location (cg-Ha)': summ(f['cg'] - f['Ha']),
        'order B: location (Hb-sf)': summ(f['Hb'] - f['sf']),
        'order B: opening (cg-Hb)': summ(f['cg'] - f['Hb']),
    }
    both = o_sf & o_cg
    rec['sets'] = dict(
        both_open=int(both.sum()), sf_only=int((o_sf & ~o_cg).sum()), cg_only=int((o_cg & ~o_sf).sum()),
        sf_only_clean=int((o_sf & ~o_cg & ~err).sum()), cg_only_clean=int((o_cg & ~o_sf & ~err).sum()),
        sf_only_err_hits=int((o_sf & ~o_cg & err & (p_sf == y_lab)).sum()),
        cg_only_err_hits=int((o_cg & ~o_sf & err & (p_cg == y_lab)).sum()),
        both_err_hits_sf=int((both & err & (p_sf == y_lab)).sum()),
        both_err_hits_cg=int((both & err & (p_cg == y_lab)).sum()),
        both_loc_changed=int((both & (p_sf != p_cg)).sum()),
        both_sf_step0_cg_later=int((both & (p_sf == 0) & (p_cg > 0)).sum()),
        both_sf_step0_cg_later_err_gain=int((both & (p_sf == 0) & (p_cg > 0) & err & (p_cg == y_lab)).sum()),
        both_sf_step0_cg_later_err_loss=int((both & (p_sf == 0) & (p_cg > 0) & (y_lab == 0)).sum()),
        both_moved_not_from_step0=int((both & (p_sf != p_cg) & (p_sf != 0)).sum()),
        median_len_sf_only=float(np.median(L[o_sf & ~o_cg])) if (o_sf & ~o_cg).any() else None,
        median_len_cg_only=float(np.median(L[o_cg & ~o_sf])) if (o_cg & ~o_sf).any() else None,
        median_len_all=float(np.median(L)),
    )

    # --- 4. length confound (answer-level)
    q = np.zeros(n, int)
    for s_ in C.SUBSETS:
        ms = sub == s_
        edges = np.quantile(L[ms], [.2, .4, .6, .8])
        q[ms] = np.searchsorted(edges, L[ms], side='right')
    strata = np.array([f'{a}|{b}' for a, b in zip(sub, q)])
    sub_strata = sub.copy()
    auc_len = auc_rows(L.astype(float), err, wa, sub_strata)
    rec['length'] = dict(
        auc_length_error_vs_clean_within_subset=f"{auc_len[0]:.3f} {np.round(ci(auc_len), 3).tolist()}",
        spearman_m_len_original=spearman(m['original'][np.isfinite(m['original'])], L[np.isfinite(m['original'])]),
        spearman_m_len_corrected=spearman(m['corrected'][np.isfinite(m['corrected'])], L[np.isfinite(m['corrected'])]),
        spearman_m_len_original_all=spearman(np.where(np.isfinite(m['original']), m['original'], -1e9), L),
        spearman_m_len_corrected_all=spearman(np.where(np.isfinite(m['corrected']), m['corrected'], -1e9), L),
    )
    a_o = auc_rows(m['original'], err, wa, sub_strata)
    a_c = auc_rows(m['corrected'], err, wa, sub_strata)
    s_o = auc_rows(m['original'], err, wa, strata)
    s_c = auc_rows(m['corrected'], err, wa, strata)
    rec['answer_auc_of_m'] = {
        'within-subset AUC original': f"{a_o[0]:.4f}", 'within-subset AUC corrected': f"{a_c[0]:.4f}",
        'within-subset diff corr-orig': f"{a_c[0]-a_o[0]:+.4f} {np.round(ci(a_c-a_o), 4).tolist()} share<=0 {np.mean((a_c-a_o)[1:] <= 0):.4f}",
        'subset x length-quintile AUC original': f"{s_o[0]:.4f}", 'subset x length-quintile AUC corrected': f"{s_c[0]:.4f}",
        'stratified diff corr-orig': f"{s_c[0]-s_o[0]:+.4f} {np.round(ci(s_c-s_o), 4).tolist()} share<=0 {np.mean((s_c-s_o)[1:] <= 0):.4f}",
    }

    # --- 5. per-subset deltas
    ps = {}
    for a in ('corrected_global', 'corrected_global_change_point'):
        pa = C.first_flag(fz[a].astype(bool), off)
        _, parts_a = C.pb_f1_boot(pa, y_lab, sub, gi, W)
        _, parts_s = C.pb_f1_boot(p_sf, y_lab, sub, gi, W)
        ps[a] = {}
        for s_ in C.SUBSETS:
            d = parts_a[s_][2] - parts_s[s_][2]
            ps[a][s_] = summ(d)
            per_subset_draws[(side, a, s_)] = d
        tot = sum(per_subset_draws[(side, a, s_)] for s_ in C.SUBSETS)
        gs = per_subset_draws[(side, a, 'gsm8k')]
        ok = np.abs(tot[1:]) > 1e-9
        share = gs[1:][ok] / tot[1:][ok]
        ps[a]['gsm8k_share_of_sum'] = (f"{gs[0]/tot[0]:.2f}, bootstrap 2.5/50/97.5 pct "
                                       f"{np.round(np.percentile(share, [2.5, 50, 97.5]), 2).tolist()}")
        # Cochran-type heterogeneity across the 4 subsets within this side
        dd = np.array([per_subset_draws[(side, a, s_)][0] for s_ in C.SUBSETS])
        vv = np.array([per_subset_draws[(side, a, s_)][1:].var() for s_ in C.SUBSETS])
        wbar = (dd / vv).sum() / (1 / vv).sum()
        Q = float(((dd - wbar) ** 2 / vv).sum())
        ps[a]['cochran_Q_df3'] = round(Q, 2)
    rec['per_subset'] = ps
    out[side] = rec

# dev-vs-test per subset (independent group sets)
het = {}
for a in ('corrected_global', 'corrected_global_change_point'):
    het[a] = {}
    for s_ in C.SUBSETS:
        dv, ts = per_subset_draws[('dev', a, s_)], per_subset_draws[('test', a, s_)]
        diff = dv[0] - ts[0]
        se = np.sqrt(dv[1:].var() + ts[1:].var())
        het[a][s_] = f"dev-test {diff:+.2f}, se {se:.2f}, z {diff/se:+.2f}"
out['dev_vs_test_per_subset'] = het
print(json.dumps(out, indent=1))
json.dump(out, open(SCR + '/mechanism_q6.json', 'w'), indent=1)

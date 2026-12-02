"""Part 3: numeric checks behind the math findings (information removed, orientation, ties, k matching, decomposition)."""
import json
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr, rankdata

sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
                   '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')
import rt_common as C  # noqa: E402

G, Pos, L, D = C.G, C.Pos, C.L, C.D
COLS = Pos.COLS


def az(x, off):
    return L.answer_z_masked(np.asarray(x, float), off, np.isfinite(x))


def between_share(x, off):
    """Share of the pooled variance explained by answer means (one-way ANOVA R^2)."""
    a = np.repeat(np.arange(len(off) - 1), np.diff(off))
    mu = np.bincount(a, x) / np.diff(off)
    return float(np.sum((mu[a] - x.mean()) ** 2) / np.sum((x - x.mean()) ** 2))


def auc(y, s):
    y = np.asarray(y, bool); r = rankdata(s); n1 = y.sum(); n0 = (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    out = {}
    tables = json.loads((C.ROOT / 'local_cache/rz_bundle_a424b15d/frozen/token_level/TABLES.json').read_text())
    for bench in ('processbench', 'prmbench'):
        rec = {}
        with np.load(Pos.REPLAY / f'{bench}_dev.npz', allow_pickle=False) as z:
            raw_dev, off_dev, w2_orig = z['raw'], z['off'], z['weights2']
            names = z['names'].astype(str)
        pool_test, _, _ = G.full_pool(bench, 'test')
        raw_test, off_test = D.readout(pool_test), pool_test.off
        ref = tables[f'{bench}/dev/T1_pos_median']
        tab = {n: {int(k): v for k, v in ref[s].items()} for n, s in
               zip(COLS, ('cs', 'rz', 'rd'))}
        rec['table'] = {n: [round(tab[n][j], 4) for j in range(10)] for n in COLS}
        # (a) information removed by answer-z
        info = {}
        for side, raw, off in (('dev', raw_dev, off_dev), ('test', raw_test, off_test)):
            pos = np.arange(off[-1]) - np.repeat(off[:-1], np.diff(off))
            n = np.diff(off)
            d = {}
            for name, j in COLS.items():
                x = raw[:, j]; zx = az(x, off)
                c = zx - np.array([tab[name].get(int(b), 0.) for b in np.minimum(pos, 9)])
                # answer mean of the corrected column vs -mean(table[pos]) (a function of the length only)
                a = np.repeat(np.arange(len(n)), n)
                mean_c = np.bincount(a, c) / n
                tmean = np.bincount(a, np.array([tab[name].get(int(b), 0.) for b in np.minimum(pos, 9)])) / n
                nonconst = np.array([np.std(x[s:e]) > 1e-12 for s, e in zip(off[:-1], off[1:])])
                d[name] = dict(between_share_raw=round(between_share(x, off), 4),
                               between_share_answer_z=round(between_share(zx, off), 6),
                               between_share_corrected=round(between_share(c, off), 4),
                               maxabs_answer_z_minus_raw=float(np.abs(zx - x).max()),
                               answer_mean_eq_minus_table_mean=float(np.abs(mean_c[nonconst] + tmean[nonconst]).max()),
                               constant_answers=int((~nonconst).sum()))
            d['n_answers'] = int(len(n)); d['one_step_answers'] = int((n == 1).sum())
            info[side] = d
        rec['information'] = info
        # (b) orientation
        fd, ft = C.frozen(bench, 'dev'), C.frozen(bench, 'test')
        rec['corr_original_corrected'] = dict(dev=float(np.corrcoef(fd['score_original'], fd['score_corrected'])[0, 1]),
                                              test=float(np.corrcoef(ft['score_original'], ft['score_corrected'])[0, 1]))
        rec['w2_original'] = {str(names[j]): round(float(w2_orig[j]), 4) for j in range(16)}
        # (c) ties and k matching
        lab = C.labels(bench, 'test')
        gap = ft['gap'].astype(bool)
        if bench == 'processbench':
            am = G.answer_max(gap, ft['score_corrected'], off_test)
            k = G.syncal_count(bench, ft['syncal_frozen'], off_test)
            o = np.sort(am)[::-1]
            rec['ties'] = dict(k=k, kth=float(o[k - 1]), k1th=float(o[k]), gap_to_next=float(o[k - 1] - o[k]),
                               n_unique_answer_max=int(len(np.unique(am))), n_answers=int(len(am)))
            amo = G.answer_max(gap, ft['score_original'], off_test)
            oo = np.sort(amo)[::-1]
            rec['ties']['syncal_tau'] = G.TAU[bench]
            rec['ties']['syncal_nearest_answer_max_gap'] = float(np.min(np.abs(amo - G.TAU[bench])))
            # decomposition of the PB change
            preds = {a: C.first_flag(ft[a].astype(bool), off_test) for a in ('syncal_frozen', 'corrected_global')}
            ps, pc = preds['syncal_frozen'], preds['corrected_global']
            err = lab.lab >= 0
            n = np.diff(off_test)
            both_open = (ps >= 0) & (pc >= 0)
            rec['decomp'] = dict(
                open_only_syncal=int(((ps >= 0) & (pc < 0)).sum()), open_only_corrected=int(((pc >= 0) & (ps < 0)).sum()),
                both_open=int(both_open.sum()), both_open_pred_changed=int((both_open & (ps != pc)).sum()),
                clean_closed_only_corrected=int((~err & (pc < 0) & (ps >= 0)).sum()),
                clean_closed_only_syncal=int((~err & (ps < 0) & (pc >= 0)).sum()),
                exact_rescued=int((err & (pc == lab.lab) & (ps != lab.lab)).sum()),
                exact_lost=int((err & (ps == lab.lab) & (pc != lab.lab)).sum()),
                rescued_in_both_open=int((err & both_open & (pc == lab.lab) & (ps != lab.lab)).sum()),
                lost_in_both_open=int((err & both_open & (ps == lab.lab) & (pc != lab.lab)).sum()),
                mean_pred_pos_both_open=dict(syncal=float(ps[both_open].mean()), corrected=float(pc[both_open].mean())),
                step0_predictions=dict(syncal=int((ps == 0).sum()), corrected=int((pc == 0).sum())),
                gold_step0=int((lab.lab == 0).sum()), gold_label_hist=np.bincount(np.minimum(lab.lab[err], 9), minlength=10).tolist(),
                pred_hist_syncal=np.bincount(np.minimum(ps[ps >= 0], 9), minlength=10).tolist(),
                pred_hist_corrected=np.bincount(np.minimum(pc[pc >= 0], 9), minlength=10).tolist(),
                mean_len_opened=dict(syncal=float(n[ps >= 0].mean()), corrected=float(n[pc >= 0].mean())),
                auc_length_error_vs_clean=auc(err, n),
                spearman_len_answer_max=dict(original=float(spearmanr(n, amo)[0]), corrected=float(spearmanr(n, am)[0])),
                auc_answer_max_error_vs_clean=dict(original=auc(err, amo), corrected=auc(err, am)),
                per_subset={s: dict(
                    opened_syncal=int(((lab.sub == s) & (ps >= 0)).sum()), opened_corrected=int(((lab.sub == s) & (pc >= 0)).sum()),
                    exact_syncal=int(((lab.sub == s) & err & (ps == lab.lab)).sum()),
                    exact_corrected=int(((lab.sub == s) & err & (pc == lab.lab)).sum()),
                    clean_syncal=int(((lab.sub == s) & ~err & (ps < 0)).sum()),
                    clean_corrected=int(((lab.sub == s) & ~err & (pc < 0)).sum())) for s in C.SUBSETS})
            # length-only partial check: AUC of answer max after removing the length rank (residual on log n)
            ln = np.log(n)
            for key, s in (('original', amo), ('corrected', am)):
                beta = np.polyfit(ln, s, 1)
                rec['decomp'].setdefault('auc_answer_max_resid_len', {})[key] = auc(err, s - np.polyval(beta, ln))
        else:
            sc = ft['score_corrected'][gap]
            k = G.syncal_count(bench, ft['syncal_frozen'], off_test)
            o = np.sort(sc)[::-1]
            rec['ties'] = dict(k=k, kth=float(o[k - 1]), k1th=float(o[k]), gap_to_next=float(o[k - 1] - o[k]),
                               n_unique=int(len(np.unique(sc))), n_gap=int(gap.sum()))
            keep = lab.keep
            rec['flags_on_correct_controls'] = {a: int((ft[a].astype(bool) & ~keep).sum())
                                                for a in ('syncal_frozen', 'corrected_global', 'corrected_global_mean')}
            # PRMScore at an exactly matched count on the OFFICIAL pool (diagnostic: uses keep, i.e. labels)
            kk = int((ft['syncal_frozen'].astype(bool) & keep).sum())
            s_k = np.where(gap & keep, ft['score_corrected'], -np.inf)
            order = np.argsort(-s_k, kind='stable')
            fl = np.zeros(len(s_k), bool); fl[order[:kk]] = True
            rec['matched_on_official_pool'] = dict(k_official=kk, prmscore_corrected=C.prmscore_indep(lab.err, fl, keep),
                                                   prmscore_syncal=C.prmscore_indep(lab.err, ft['syncal_frozen'].astype(bool), keep))
        out[bench] = rec
        print(bench, json.dumps(rec, indent=1), flush=True)
    (C.SCRATCH / 'part3_math.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

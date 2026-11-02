"""raw_prm_count_socratic_v1, as frozen in PROTOCOL.json.   python confirm.py  -> RESULTS.json, run.log"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'raw_prm_count_v1'))
import raw_count as RC  # noqa: E402
SC, M, S1, K, S8, E = RC.SC, RC.M, RC.S1, RC.K, RC.S8, RC.E
CTRL = json.loads((HERE.parent / 'raw_prm_count_v1/CONTROLS.json').read_text())['arms']


def run(bench):
    src, raw, c0 = {}, [], None
    for p in M.PRMS:
        c = E.load(bench, p); c0 = c0 or c
        assert list(c.ids) == list(c0.ids) and np.array_equal(c.off, c0.off) and np.array_equal(c.err, c0.err)
        src[f'PRM_{p}'] = E.answer_z(c.arms[K.prm_arm(c)], c.off); src[f'TELE_{p}'] = c.arms['TELE_N16']
        if bench == 'prmbench':
            Z = np.load(RC.DATA / f'ABL5_SCORES_{p}.npz'); assert np.array_equal(Z['offsets'], c.off); r = Z['native_error_flag'].astype(bool)
        else:
            r = c.arms['PRMPROB'] > .5
        raw.append(np.where(r, 1., -1.))
    c = c0; off = c.off; names = list(src); _, ans_eval = K.eval_rows(c, bench)
    if bench == 'socratic':
        c.groups = np.array([u.split(':')[-1] for u in c.ids])
    C8 = np.column_stack([E.answer_z(src[n], off) for n in names])
    V = np.column_stack([np.where(M.gap_flags(c, src[n]), 1., -1.) for n in names]); N = np.column_stack(raw)
    tele = [names.index(f'TELE_{p}') for p in M.PRMS]; ia8 = names.index(M.ANCHOR); ia4 = M.PRMS.index('qwen_prm_72b')
    s_l, _ = S8.fit(V, anchor=V.mean(1)); rank = s_l + 1e-6 * C8.mean(1)
    wa = E.per_answer_auc(c.err, rank, off, None); wa[~ans_eval] = np.nan
    keep = c.keep.astype(bool); ka = c.keep[off[:-1]].astype(bool) & ans_eval
    true_k = np.add.reduceat((c.err.astype(bool) & keep).astype(int), off[:-1])
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    st_of = lambda k: (wa, E.counts_by_answer(c, E.topk_flags(rank, off, k)) * ans_eval[:, None])
    st = {'GAP': st_of(E.gap_counts(E.answer_z(rank, off), off)), 'TRUE_K': st_of(np.maximum(true_k, 0))}
    out, est = {}, {}
    for n, (X, a) in {'SPEC8': (V, ia8), 'REPLACE8': (np.column_stack([N, V[:, tele]]), ia4),
                      'SPEC12': (np.column_stack([N, V]), ia4), 'SPEC4_RAW': (N, ia4)}.items():
        sp = M.spectral_binary(X, anchor=a); p = SC.posterior(X, sp['psi'], sp['eta'], float(sp['prevalence']))
        kh = np.add.reduceat(p, off[:-1]); st[n] = st_of(np.maximum(1, np.rint(kh)))
        est[n] = dict(prevalence=float(sp['prevalence']), spearman_sum_true=float(spearmanr(kh[ka], true_k[ka]).statistic))
    for n, s in st.items():
        o = dict(prmscore=S8.point(c, s)['gap_prmscore'], **est.get(n, {}))
        if n != 'GAP':
            o['minus_GAP'] = S8.boot(c, s, st['GAP'], Wa)['official']
        if n not in ('GAP', 'SPEC8'):
            o['minus_SPEC8'] = S8.boot(c, s, st['SPEC8'], Wa)['official']
        out[n] = o
    out['_info'] = dict(n_answers=len(c.ids), n_groups=int(len(np.unique(c.groups))), true_prevalence=float(c.err[keep].mean()),
                        true_mean_count=float(true_k[ka].mean()), raw_flag_rates=(N > 0).mean(0).round(4).tolist())
    return out


def main():
    res = {}
    for b in ('prmbench', 'socratic'):
        res[b] = run(b)
        if b == 'prmbench':
            S1.gate('PRMBench GAP', res[b]['GAP']['prmscore'], CTRL['SPEC8']['prmscore'] - CTRL['SPEC8']['minus_GAP']['delta'])
            S1.gate('PRMBench REPLACE8', res[b]['REPLACE8']['prmscore'], CTRL['REPLACE8']['prmscore'])
        for n, o in res[b].items():
            if n == '_info':
                print(b, o); continue
            print(f"{b:9s} {n:10s} PRMScore {o['prmscore']:.2f}" + (f"  vs GAP {o['minus_GAP']['delta']:+.2f} {np.round(o['minus_GAP']['ci'], 2)}" if 'minus_GAP' in o else '')
                  + (f"  vs SPEC8 {o['minus_SPEC8']['delta']:+.2f} {np.round(o['minus_SPEC8']['ci'], 2)}" if 'minus_SPEC8' in o else '')
                  + (f"  prev {o['prevalence']:.3f} rho {o['spearman_sum_true']:.3f}" if 'prevalence' in o else ''), flush=True)
    s = res['socratic']['REPLACE8']
    res['readings'] = dict(S1=s['minus_GAP']['ci'][0] > 0, S2=s['minus_SPEC8']['ci'][0] > 0)
    res['parity'] = S1.PAR
    (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['readings']))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

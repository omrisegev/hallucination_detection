"""N3: event-locked family profiles around the first error (PREREG_N3.md). Usage: python n3_profiles.py <hd_collection_data>"""
import sys, json, re
from pathlib import Path
import numpy as np
UP = Path(sys.argv[1]); OUT = Path(__file__).resolve().parent
FAM = {'level': ['q15_H1', 'q15_VE1', 'logprob_margin', 'true_tail50', 'energy_level'],
       'surprise': ['chosen_surprisal', 'realized_z', 'realized_drv'],
       'change': ['energy_innovation', 'top15_turnover', 'top50_js', 'dominant_freq16', 'bocpd_p0'],
       'digits': ['digit_alternative', 'digit_spread', 'digit_alternative_innovation']}
RS = np.arange(-3, 6); CAP = 30; NB = 2000; SEED = 20261219


def load(bench):
    Z = np.load(UP / f'crop_ares_v1/channels/SCORES_sa_qwen_prm_{bench}_CHANNELS.npz')
    S = np.load(UP / f'crop_ares_v1/scores/SCORES_sa_qwen_prm_{bench}.npz')
    uids = Z['uids'].astype(str); off = Z['offsets']; X = Z['channels__N16'].astype(float); names = list(Z['channel_names__N16'])
    assert (S['uids'].astype(str) == uids).all() and S['nonempty'].all() and len(S['nonempty']) == len(X)
    G = {g['uid']: g for g in json.load(open(UP / f'crop_ares_v1/gold/{bench}.json'))}
    corr = [np.asarray(G[u]['correct'], bool) for u in uids]
    assert all(len(c) == b - a for c, a, b in zip(corr, off[:-1], off[1:]))
    pos = np.concatenate([np.minimum(np.arange(b - a), CAP) for a, b in zip(off[:-1], off[1:])])
    mu = np.stack([X[pos == p].mean(0) for p in range(CAP + 1)]); Xd = X - mu[pos]   # label-free position detrend
    F = {f: Xd[:, [names.index(c) for c in cs]].mean(1) for f, cs in FAM.items()}
    if bench == 'processbench':
        SP = json.load(open(UP / 'ssl_one_experiment_v1/inputs/SPLIT.json'))['processbench']
        keep = np.array([SP[u][1] == 'dev' for u in uids]); grp = np.array([SP[u][0] for u in uids])
    else:
        keep = np.ones(len(uids), bool); grp = np.array([re.sub(r'-(GPT-5|claude-sonnet-4|gemini-2\.5-pro)$', '', u) for u in uids])
    return dict(uids=uids, off=off, corr=corr, F=F, keep=keep, grp=grp)


def profiles(D):
    W = [i for i in range(len(D['uids'])) if D['keep'][i] and (~D['corr'][i]).any()]
    k = {i: int(np.argmax(~D['corr'][i])) for i in W}
    # per-answer value at each r (nan if out of range)
    V = {f: np.full((len(W), len(RS)), np.nan) for f in FAM}
    L = np.full((len(W), len(RS)), np.nan)  # label of the step at r (1 wrong, 0 correct)
    for a, i in enumerate(W):
        o0, n = D['off'][i], len(D['corr'][i])
        for c, r in enumerate(RS):
            j = k[i] + r
            if 0 <= j < n:
                for f in FAM: V[f][a, c] = D['F'][f][o0 + j]
                L[a, c] = float(~D['corr'][i][j])
    return W, V, L


def stats(V, rows):
    P = {f: np.nanmean(v[rows], 0) for f, v in V.items()}
    post = slice(4, 7)  # r=+1..+3 (RS index 4,5,6); r=0 index 3
    dl = np.nanmean(P['level'][post]) - P['level'][3]; dc = np.nanmean(P['change'][post]) - P['change'][3]
    ds = np.nanmean(P['surprise'][post]) - P['surprise'][3]
    return P, dict(D=dl - dc, d_level=dl, d_change=dc, d_surprise=ds,
                   argmax={f: int(RS[np.nanargmax(p)]) for f, p in P.items()})


def main():
    res = {}
    for bench in ('processbench', 'hard2verify'):
        D = load(bench); W, V, L = profiles(D)
        g = D['grp'][W]; ug, inv = np.unique(g, return_inverse=True); mem = [np.flatnonzero(inv == j) for j in range(len(ug))]
        P, st = stats(V, np.arange(len(W)))
        rng = np.random.default_rng(SEED); B = []; Pb = {f: [] for f in FAM}
        for _ in range(NB):
            rows = np.concatenate([mem[j] for j in rng.integers(0, len(ug), len(ug))])
            pb, sb = stats(V, rows); B.append(sb)
            for f in FAM: Pb[f].append(pb[f])
        ci = lambda key: [float(np.percentile([b[key] for b in B], 2.5)), float(np.percentile([b[key] for b in B], 97.5))]
        am_share = {f: float(np.mean([b['argmax'][f] == st['argmax'][f] for b in B])) for f in FAM}
        p1 = st['argmax']['change'] == 0; p2 = st['argmax']['surprise'] == 0; p3 = 1 <= st['argmax']['level'] <= 5
        Dci = ci('D'); p4 = Dci[0] > 0
        verdict = 'SUPPORTED' if (p4 and p1 + p2 + p3 >= 2) else ('CONTRADICTED' if Dci[1] < 0 else 'INCONCLUSIVE')
        r = dict(n_wrong=len(W), n_groups=len(ug), n_at_r={int(rr): int((~np.isnan(V['level'][:, c])).sum()) for c, rr in enumerate(RS)},
                 profile={f: [float(x) for x in P[f]] for f in FAM},
                 profile_ci={f: [[float(np.nanpercentile(np.array(Pb[f])[:, c], 2.5)), float(np.nanpercentile(np.array(Pb[f])[:, c], 97.5))] for c in range(len(RS))] for f in FAM},
                 argmax=st['argmax'], argmax_boot_share=am_share, D=st['D'], D_ci=Dci,
                 d_level=[st['d_level']] + ci('d_level'), d_change=[st['d_change']] + ci('d_change'), d_surprise=[st['d_surprise']] + ci('d_surprise'),
                 P1=bool(p1), P2=bool(p2), P3=bool(p3), P4=bool(p4), verdict=verdict)
        if bench == 'hard2verify':  # secondary: post-error steps split by own label
            post = RS > 0; sec = {}
            for f in FAM:
                v = V[f][:, post]; lab = L[:, post]
                sec[f] = dict(post_wrong=float(np.nanmean(v[lab == 1])), post_correct=float(np.nanmean(v[lab == 0])),
                              n_wrong=int((lab == 1).sum()), n_correct=int((lab == 0).sum()))
            r['secondary_post_by_label'] = sec
            r['share_post_error_steps_labeled_wrong'] = float(np.nanmean(L[:, post]))
        res[bench] = r
        print(bench, 'n_wrong', len(W), 'argmax', st['argmax'], 'share', {f: round(x, 2) for f, x in am_share.items()})
        for f in FAM: print('  ', f, ' '.join(f'{x:+.2f}' for x in P[f]))
        print('   D', round(st['D'], 3), [round(x, 3) for x in Dci], 'dL', round(st['d_level'], 3), 'dC', round(st['d_change'], 3), 'dS', round(st['d_surprise'], 3), '->', verdict)
        if 'secondary_post_by_label' in r: print('   secondary', r['secondary_post_by_label'], r['share_post_error_steps_labeled_wrong'])
    (OUT / 'RESULTS_N3.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

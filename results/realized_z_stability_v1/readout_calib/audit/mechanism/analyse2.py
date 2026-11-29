from common import *
from analyse_helpers import within_auc, fused_eval
from scipy.stats import spearmanr
cache = pickle.load(open(OUT / 'cache.pkl', 'rb'))
SEL = json.load(open(EXP / 'SELECTION.json')); PER = list(SEL['per_channel_choice'].values()); N16 = L.N16
res = {}
for bench, side, P, edges in pools():
    key = f'{bench}/{side}'; R = res[key] = {}
    fw = CB.first_wrong(P); sm = CB.strata(P, fw, edges)
    zpos = L.answer_z(P.pos.astype(float), P.off); zlen = L.answer_z(np.log(np.maximum(P.ntok, 1)).astype(float), P.off)
    R['cue_within'] = dict(zpos=within_auc(zpos, P), zlen=within_auc(zlen, P), zlen_later=within_auc(zlen, P, 'later'), zpos_all=within_auc(zpos, P, 'all'), zlen_all=within_auc(zlen, P, 'all'))
    top = cache[bench, side, 'top10']
    for arm in ARMS:
        c = cache[bench, side, arm]; X, s, Wt = c['X'], c['s'], c['W']
        d = dict(within_all=within_auc(s, P, 'all'), within_later=within_auc(s, P, 'later'))
        # argmax hit (k=1)
        d.update({f'k1_{a}': b for a, b in fused_eval(P, s, k=1).items() if a in ('PRMScore', 'SLA')})
        # weight vs accuracy agreement
        acc = np.array([within_auc(X[:, j], P) for j in range(16)])
        We = np.abs(Wt * X.std(0)); d['spearman_absw_vs_absauc'] = float(spearmanr(We, np.abs(acc - .5))[0])
        d['n_sign_conflict'] = [N16[j] for j in range(16) if np.sign(Wt[j]) != np.sign(acc[j] - .5)]
        d['w_share_weak5'] = float(We[6:11].sum() / We.sum()); d['w_share_strong'] = float(We[[0, 1, 2, 3, 4, 5]].sum() / We.sum())
        d['w_share_step5'] = float(We[11:].sum() / We.sum()); d['w_share_digits'] = float(We[13:].sum() / We.sum())
        R[arm] = d
    # single-channel swaps from top10 -> per-channel choice (and -> mean)
    raw0 = raw_with(P, 'top10'); sw = {}
    def run(raw):
        X = L.r0_cols(raw, P.act, P.off); s, Wt, meta = L.lsml_linear(X)
        e = fused_eval(P, s); e['within'] = within_auc(s, P); e['K'] = meta['K']; return e
    for cidx in range(11):
        for rd in sorted({PER[cidx], 'mean'} - {'top10'}):
            raw = raw0.copy(); raw[:, cidx] = SD.candidate(P, cidx, rd); sw[f'{N16[cidx]}->{rd}'] = run(raw)
    groups = {'weak5->perchan': [6, 7, 8, 9, 10], 'strong6->perchan': [0, 1, 2, 3, 4, 5], 'weak5->mean': [6, 7, 8, 9, 10], 'strong6->mean': [0, 1, 2, 3, 4, 5]}
    for nm, idx in groups.items():
        raw = raw0.copy()
        for cidx in idx: raw[:, cidx] = SD.candidate(P, cidx, 'mean' if nm.endswith('mean') else PER[cidx])
        sw[nm] = run(raw)
    R['swaps'] = sw
    m = 'PRMScore' if bench == 'prmbench' else 'SLA'
    print(key, 'cues', {a: round(b, 3) for a, b in R['cue_within'].items()})
    for arm in ARMS: print('  ', arm, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in R[arm].items()})
    for nm, e in sw.items(): print('    swap', nm, round(e[m], 2), round(e['within'], 4), 'K', e['K'], flush=True)
json.dump(res, open(OUT / 'ANALYSIS2.json', 'w'), indent=1, default=float)

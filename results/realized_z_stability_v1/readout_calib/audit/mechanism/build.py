from common import *
cache = {}
for bench, side, P, edges in pools():
    for arm in ARMS:
        raw = raw_with(P, arm)
        X = L.r0_cols(raw, P.act, P.off); s, Wt, meta = L.lsml_linear(X)
        _, d = L.lsml(X)
        f = L.gap_flags(s, P.off)
        cache[bench, side, arm] = dict(raw=raw, X=X, s=s, W=Wt, meta=meta, f=f,
            gw=[(list(map(int, i)), np.asarray(w).tolist()) for i, w in d['group_weights']], cw=np.asarray(d['cross_weights']).tolist())
        r = RA.score_flags(P, f)
        print(bench, side, arm, {k: round(v, 3) for k, v in r.items() if not k.startswith('_')}, 'K', meta['K'], meta['groups'], flush=True)
pickle.dump(cache, open(OUT / 'cache.pkl', 'wb'))

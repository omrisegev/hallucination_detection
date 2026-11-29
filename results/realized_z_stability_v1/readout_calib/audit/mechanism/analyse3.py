from common import *
from analyse_helpers import within_auc, fused_eval
cache = pickle.load(open(OUT / 'cache.pkl', 'rb'))
SEL = json.load(open(EXP / 'SELECTION.json')); PER = list(SEL['per_channel_choice'].values()); N16 = L.N16
def resid(s, Z, off):
    """Per-answer z of s, then remove the pooled linear fit on per-answer z of length and position."""
    zs = L.answer_z(s, off); b, *_ = np.linalg.lstsq(Z, zs, rcond=None); return zs - Z @ b, b
res = {}
for bench, side, P, edges in pools():
    key = f'{bench}/{side}'; R = res[key] = {}
    fw = CB.first_wrong(P); sm = CB.strata(P, fw, edges)
    zpos = L.answer_z(P.pos.astype(float), P.off); zlen = L.answer_z(np.log(np.maximum(P.ntok, 1)).astype(float), P.off)
    Z = np.column_stack([zlen, zpos])
    raw0 = raw_with(P, 'top10'); variants = {a: cache[bench, side, a]['raw'] for a in ARMS}
    r = raw0.copy(); r[:, :6] = np.column_stack([SD.candidate(P, c, 'mean') for c in range(6)]); variants['strong6->mean'] = r
    r = raw0.copy(); r[:, 0] = SD.candidate(P, 0, 'mean'); variants['q15_H1->mean'] = r
    for nm, raw in variants.items():
        X = L.r0_cols(raw, P.act, P.off); s, Wt, _ = L.lsml_linear(X)
        e = np.mean(X * np.sign(cache[bench, side, 'top10']['W']), 1)
        out = {}
        for fn, sc in (('lsml', s), ('equal', e)):
            rs, b = resid(sc, Z, P.off); m = 'all' if bench == 'processbench' else 'prior'
            out[fn] = dict(corr_zlen=float(np.corrcoef(sc, zlen)[0, 1]), corr_zpos=float(np.corrcoef(sc, zpos)[0, 1]),
                           within=within_auc(sc, P, m), within_resid=within_auc(rs, P, m), strat=float(CB.sauc(sc, *sm)),
                           main=fused_eval(P, sc)['PRMScore' if bench == 'prmbench' else 'SLA'],
                           main_resid=fused_eval(P, rs)['PRMScore' if bench == 'prmbench' else 'SLA'])
        R[nm] = out
        print(key, f'{nm:15s}', {fn: {a: round(v, 3) for a, v in d.items()} for fn, d in out.items()}, flush=True)
json.dump(res, open(OUT / 'ANALYSIS3.json', 'w'), indent=1)

"""N1: reader state at the first error (PREREG_N1.md). Usage: python n1_kus.py <hd_collection_data root> <out dir>"""
import sys, json
from pathlib import Path
import numpy as np

UP = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
NB = 2000; SEED = 20261219; QS = (.75, .66, .85); CAP = 9
SPLIT = json.load(open(UP / 'ssl_one_experiment_v1/inputs/SPLIT.json'))
GEN = json.load(open(HERE / 'PB_GENERATOR.json'))


def labels(bench, uids, nsteps):
    if bench == 'processbench':
        G = {g['uid']: g for g in json.load(open(UP / 'crop_ares_v1/gold/processbench.json'))}
        out = []
        for u, n in zip(uids, nsteps):
            c = np.asarray(G[u]['correct'], bool); assert len(c) == n
            out.append(int(np.argmax(~c)) if (~c).any() else -1)
        return out
    L = {x['idx']: x for x in json.load(open(UP / 'ssl_one_experiment_v1/inputs/prmbench_C_labels.json'))}
    out = []
    for u, n in zip(uids, nsteps):
        assert L[u]['n_steps'] == n
        e = L[u]['error_steps']; out.append(min(e) - 1 if e else -1)
    return out


def step_stats(bench):
    T = np.load(UP / f'ssl_one_experiment_v1/tokens/TOK_{bench}_C.npz')
    uids = T['uids'].astype(str); so = T['step_off']; to = T['tok_off']; span = T['span']; ne = T['nonempty']
    cs = T['cs'].astype(float); ex = T['ex'].astype(float); ve = T['ve'].astype(float); H = cs - ex
    Z = np.full(len(span), np.nan); Lv = np.full(len(span), np.nan)
    for i in range(len(uids)):
        t0 = to[i]
        for j in range(so[i], so[i + 1]):
            a, b = span[j]
            if not ne[j] or b <= a: continue
            sl = slice(t0 + a, t0 + b); n = b - a
            Z[j] = ex[sl].sum() / np.sqrt(ve[sl].sum() + .01 * n)
            h = H[sl]; k = min(10, n); Lv[j] = np.sort(h)[-k:].mean()
    ntok = np.where(ne, span[:, 1] - span[:, 0], 0)
    return uids, so, Z, Lv, ntok


def run(bench):
    uids, so, Z, Lv, ntok = step_stats(bench)
    sp = SPLIT[bench]; dev = np.array([sp[u][1] == 'dev' for u in uids]); grp = np.array([sp[u][0] for u in uids])
    ns = np.diff(so); fe = labels(bench, uids, ns)
    ans = np.repeat(np.arange(len(uids)), ns); idx = np.concatenate([np.arange(n) for n in ns])
    rel = np.concatenate([np.arange(n) / max(n - 1, 1) for n in ns])
    keep = dev[ans] & np.isfinite(Z) & np.isfinite(Lv)
    pos = np.minimum(idx, CAP)
    for X in (Z, Lv):  # label-free detrend by step index, over all dev steps
        med = {p: np.median(X[keep & (pos == p)]) for p in range(CAP + 1)}
        X[keep] -= np.array([med[p] for p in pos[keep]])
    fe_a = np.array(fe)[ans]
    is_err = keep & (fe_a >= 0) & (idx == fe_a)
    is_cor = keep & ((fe_a < 0) | (idx < fe_a))
    # strata: rel-position decile x ntok tercile (tercile cut on all kept steps)
    t1, t2 = np.quantile(ntok[keep], [1 / 3, 2 / 3])
    strat = np.minimum((rel * 10).astype(int), 9) * 3 + (ntok > t1) + (ntok > t2)
    res = {}
    for q in QS:
        zq, lq = np.quantile(Z[keep], q), np.quantile(Lv[keep], q)
        l25, zmed = np.quantile(Lv[keep], .25), np.quantile(Z[keep], .5)
        hz, hl = Z >= zq, Lv >= lq
        C = {'K': hz & ~hl, 'KU': hz & hl, 'U': ~hz & hl, 'S': ~hz & ~hl}
        C['KorKU'] = hz; C['Mstrict'] = C['S'] & (Lv < l25) & (Z < zmed)
        res[str(q)] = dict(thr=dict(z=float(zq), l=float(lq)), **summ(C, is_err, is_cor, strat, ans, grp, uids, bench))
    return res


def shares(C, e_idx, c_idx, strat, wts_c):
    out = {}
    for k, m in C.items():
        se = m[e_idx].mean(); sc = np.average(m[c_idx], weights=wts_c)
        out[k] = (se, sc, se - sc)
    return out


def matched_w(strat, e_idx, c_idx):
    ce = np.bincount(strat[e_idx], minlength=30).astype(float); cc = np.bincount(strat[c_idx], minlength=30).astype(float)
    w = np.where(cc > 0, ce / np.maximum(cc, 1), 0.)
    return w[strat[c_idx]]


def summ(C, is_err, is_cor, strat, ans, grp, uids, bench):
    E = np.flatnonzero(is_err); Cc = np.flatnonzero(is_cor)
    point = shares(C, E, Cc, strat, matched_w(strat, E, Cc))
    # cluster bootstrap by group
    ga = grp[ans]; ug, inv = np.unique(ga, return_inverse=True)
    Eg = [[] for _ in ug]; Cg = [[] for _ in ug]
    for i in E: Eg[inv[i]].append(i)
    for i in Cc: Cg[inv[i]].append(i)
    Eg = [np.array(x, int) for x in Eg]; Cg = [np.array(x, int) for x in Cg]
    rng = np.random.default_rng(SEED); B = []
    for _ in range(NB):
        s = rng.integers(0, len(ug), len(ug))
        e = np.concatenate([Eg[j] for j in s]); c = np.concatenate([Cg[j] for j in s])
        B.append(shares(C, e, c, strat, matched_w(strat, e, c)))
    out = dict(n_err=int(len(E)), n_cor=int(len(Cc)), point={k: list(map(float, v)) for k, v in point.items()},
               boot={k: np.array([[b[k][0], b[k][2]] for b in B]) for k in C})
    if bench == 'processbench':  # writer split (P4)
        wr = np.array([GEN[u] for u in uids])[ans]
        fam = np.where(wr == 'Qwen2.5-Math-7B-Instruct', 'self', np.where(np.char.startswith(wr.astype(str), 'Qwen'), 'qwen_other', 'llama'))
        out['writer'] = {}
        for f in ('self', 'qwen_other', 'llama'):
            e = E[fam[E] == f]; c = Cc[fam[Cc] == f]
            out['writer'][f] = dict(n_err=int(len(e)), point={k: list(map(float, v)) for k, v in shares(C, e, c, strat, matched_w(strat, e, c)).items()})
            bb = []
            for _ in range(NB // 4):
                s = rng.integers(0, len(ug), len(ug)); sel = np.zeros(len(ug), int); np.add.at(sel, s, 1)
                ee = np.repeat(e, sel[inv[e]]); cc_ = np.repeat(c, sel[inv[c]])
                bb.append(shares(C, ee, cc_, strat, matched_w(strat, ee, cc_))['KorKU'][2])
            out['writer'][f]['KorKU_excess_ci'] = [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]
    return out


def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main():
    R = {b: run(b) for b in ('processbench', 'prmbench')}
    final = {}
    for q in map(str, QS):
        pb, pr = R['processbench'][q], R['prmbench'][q]
        d1 = pr['boot']['KorKU'][:, 1] - pb['boot']['KorKU'][:, 1]            # P1 excess K+KU PRMB - PB
        d2 = pb['boot']['S'][:, 0] - pr['boot']['S'][:, 0]                    # P2 share S among errors PB - PRMB
        d3 = pb['boot']['U'][:, 1] - pr['boot']['U'][:, 1]                    # P3 excess U PB - PRMB
        p1 = pr['point']['KorKU'][2] - pb['point']['KorKU'][2]; p2 = pb['point']['S'][0] - pr['point']['S'][0]
        p3 = pb['point']['U'][2] - pr['point']['U'][2]
        c1, c2, c3 = ci(d1), ci(d2), ci(d3)
        verdict = 'SUPPORTED' if (c1[0] > 0 and c2[0] > 0) else ('CONTRADICTED' if (c1[1] < 0 or c2[1] < 0) else 'INCONCLUSIVE')
        w = pb['writer']; ex = {f: w[f]['point']['KorKU'][2] for f in w}
        final[q] = dict(
            thresholds={b: R[b][q]['thr'] for b in R}, n={b: [R[b][q]['n_err'], R[b][q]['n_cor']] for b in R},
            shares={b: {k: dict(err=v[0], cor_matched=v[1], excess=v[2], err_ci=ci(R[b][q]['boot'][k][:, 0]), excess_ci=ci(R[b][q]['boot'][k][:, 1]))
                        for k, v in R[b][q]['point'].items()} for b in R},
            P1=dict(diff=p1, ci=c1), P2=dict(diff=p2, ci=c2), P3=dict(diff=p3, ci=c3),
            P4=dict(excess={f: dict(KorKU=ex[f], ci=w[f]['KorKU_excess_ci'], n_err=w[f]['n_err']) for f in w},
                    ordered=bool(ex['llama'] > ex['qwen_other'] > ex['self'])),
            writer_shares={f: w[f]['point'] for f in w}, verdict=verdict)
    (OUT / 'RESULTS_N1.json').write_text(json.dumps(final, indent=1))
    for q, f in final.items():
        print('q', q, f['verdict'], 'P1', round(f['P1']['diff'], 3), [round(x, 3) for x in f['P1']['ci']],
              'P2', round(f['P2']['diff'], 3), [round(x, 3) for x in f['P2']['ci']], 'P3', round(f['P3']['diff'], 3), [round(x, 3) for x in f['P3']['ci']])
        for b in f['shares']:
            print(' ', b, {k: (round(v['err'], 3), round(v['cor_matched'], 3), round(v['excess'], 3)) for k, v in f['shares'][b].items()})
        print('  P4', {k: (round(v['KorKU'], 3), [round(x, 3) for x in v['ci']], v['n_err']) for k, v in f['P4']['excess'].items()}, f['P4']['ordered'])


if __name__ == '__main__':
    main()

"""Stage 2 (CPU): views, L-SML, readouts, metrics and go rule per PREREG.md (+A1-A4).
  python stage2.py SUMMARY.json OUT_DIR
Label-free part first (views, orientation, L-SML fit, flags); labels are joined only in evaluate().

Decisions not fixed by PREREG text (declared here before labels are read; all label-free):
- Equality: repo grader = data_loaders._normalize_math_answer + numeric-then-string equality (paper_exact.evaluator.math_equal).
- t = m: q(m) := 1 (PREREG); answer entropy H(m) := 0 (the full answer states a_orig); L(m) (mean logprob) undefined ->
  V3 of a last-step candidate is set to the median of V3 over candidates before z-scoring.
- Answer entropy: categories = normalized answers; "no boxed" is one category.
- Orientation (primary, theory, fixed 2026-12-20 before any label; the smoke showed J anti-correlated with G, so the
  anchor-to-G convention would flip the PREREG's J>0 direction): all views +1 = "the step after which the reader is more
  committed / confident" (J up, answer entropy down, continuation logprob up) and G up. Sensitivity arm: G-anchored signs
  (sign of Spearman with G). z-score over items, then spectral_utils.fusion_utils.lsml_continuous defaults.
- A4 sensitivity (truncated continuations dropped from q): J replaced by Jd = qd(c+1) - qd(c); where Jd is undefined
  (all continuations of a prefix truncated) J is used. Same orientation/L-SML settings (readout R1_SML_truncdrop).
- R3 (gold-answer anchored) not run: the PB gold file has no gold final answer; reported as not covered.
- R1 (context): top-3 G steps in G order; only steps that are in the TAU candidate set have J (no generation elsewhere);
  steps without J are skipped. Coverage reported.
"""
import json, sys, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from spectral_utils.data_loaders import _normalize_math_answer
from spectral_utils.fusion_utils import lsml_continuous
from scipy.stats import spearmanr, rankdata

SEED = 20261219
GOLD = Path('C:/Users/omris/TAU/hd_collection_data/crop_ares_v1/gold/processbench.json')


def norm(a):
    if a is None:
        return None
    v = _normalize_math_answer(a)
    return v if v else None


def eq(a, b):
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (ValueError, TypeError):
        return a.strip() == b.strip()


def entropy(ans):
    keys = []
    for a in ans:
        k = next((x for x in keys if (x is None and a is None) or (x is not None and a is not None and eq(a, x))), '__new__')
        keys.append(a if k == '__new__' else k)
    _, c = np.unique(np.array([str(k) for k in keys]), return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def label_free(summary, rows, Gz):
    S = summary['gen']; A = summary['a_orig']
    uids, off, G = Gz['uids'].astype(str), Gz['off'], Gz['G']
    per = {}
    for i, u in enumerate(uids):
        if u not in A:          # smoke / partial summaries
            continue
        r = rows[u]; m = len(r['steps']); g = G[off[i]:off[i + 1]]
        ao = norm(A[u]['a_orig'])
        q, H, L, qd, trunc = {}, {}, {}, {}, {}
        for t in r['t_list']:
            s = S[f'{u}|{t}']
            if 'failure' in s:
                continue
            ah = [norm(x) for x in s['a_hat']]
            hit = [eq(x, ao) for x in ah]
            q[t] = float(np.mean(hit)); H[t] = entropy(ah); L[t] = float(np.mean(s['mlp']))
            keep = [h for h, f in zip(hit, s['finish']) if f == 'stop']
            qd[t] = float(np.mean(keep)) if keep else np.nan
            trunc[t] = float(np.mean([f == 'length' for f in s['finish']]))
        q[m], H[m], qd[m] = 1.0, 0.0, 1.0
        items = []
        for c in r['candidates']:
            if c not in q or (c + 1) not in q:
                items.append(dict(c=c, ok=False)); continue
            items.append(dict(c=c, ok=True, G=float(g[c]), J=q[c + 1] - q[c], V2=H[c] - H[c + 1],
                              V3=(L[c + 1] - L[c]) if (c + 1) in L else np.nan, Jd=qd[c + 1] - qd[c]))
        per[u] = dict(m=m, g=g, items=items, q=q, qd=qd, trunc=trunc, subset=r['subset'], problem=r['problem'],
                      source=A[u]['source'])
    return per


def fit_sml(per, anchor=False, key='sml', jkey='J'):
    it = [(u, k) for u, d in per.items() for k, x in enumerate(d['items']) if x['ok']]
    def jv(x):
        return x['J'] if (jkey == 'J' or not np.isfinite(x[jkey])) else x[jkey]
    X = np.array([[x['G'], jv(x), x['V2'], x['V3']] for x in (per[u]['items'][k] for u, k in it)], float)
    med = np.nanmedian(X[:, 3]); n_imp = int(np.isnan(X[:, 3]).sum()); X[np.isnan(X[:, 3]), 3] = med
    signs = [1.0] + ([float(np.sign(spearmanr(X[:, 0], X[:, j])[0]) or 1.0) for j in (1, 2, 3)] if anchor else [1.0, 1.0, 1.0])
    rho = np.array(spearmanr(X).correlation)
    Z = (X * signs - (X * signs).mean(0)) / (X * signs).std(0)
    fused, meta = lsml_continuous(*[Z[:, j] for j in range(4)])
    for (u, k), f in zip(it, fused):
        per[u]['items'][k][key] = float(f)
    info = dict(n_items=len(it), v3_imputed_last_step=n_imp, signs=dict(zip(('G', 'J', 'V2', 'V3'), signs)),
                spearman=rho.round(4).tolist(), groups=np.asarray(meta.get('c')).tolist(),
                K=int(meta.get('K', -1)) if meta.get('K') is not None else None,
                group_weights=[(np.asarray(i).tolist(), np.asarray(w).round(4).tolist()) for i, w in meta.get('group_weights', [])],
                cross_weights=np.asarray(meta.get('cross_weights')).round(4).tolist(), degenerate=meta.get('degenerate'))
    return info


def flags(per):
    out = {}
    for u, d in per.items():
        g, m = d['g'], d['m']
        r0 = int(np.argmax(g))                                    # ties -> earliest (np.argmax)
        ok = [x for x in d['items'] if x['ok']]
        r1sml = min(ok, key=lambda x: (-x['sml'], x['c']))['c'] if ok else r0
        r1sml_anchor = min(ok, key=lambda x: (-x['sml_anchor'], x['c']))['c'] if ok else r0
        r1sml_td = min(ok, key=lambda x: (-x['sml_td'], x['c']))['c'] if ok else r0
        jmap = {x['c']: x for x in ok}
        top3 = list(np.argsort(-g, kind='stable')[:3])
        cov = sum(int(c) in jmap for c in top3)
        r1 = next((int(c) for c in top3 if int(c) in jmap and jmap[int(c)]['J'] > 0), r0)
        okc = sorted(ok, key=lambda x: -x['G'])
        allneg = all(x['J'] <= 0 for x in ok) if ok else True
        out[u] = dict(R0=r0, R1_SML=r1sml, R1_SML_anchorG=r1sml_anchor, R1_SML_truncdrop=r1sml_td, R1=r1, top3_cov=cov, n_top3=len(top3), allJneg=allneg,
                      maxJ=max((x['J'] for x in ok), default=np.nan), R1_first_cand_Jpos=next((x['c'] for x in okc if x['J'] > 0), r0))
    return out


def boot_ci(diff, groups, seed=SEED, draws=2000):
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(ug)); cnt = np.bincount(inv, minlength=len(ug))
    st = []
    for _ in range(draws):
        b = rng.integers(0, len(ug), len(ug))
        st.append(sums[b].sum() / cnt[b].sum())
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def auc(pos, neg):
    x = np.r_[pos, neg]; r = rankdata(x)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(per, fl, info):
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    fe = {}
    for u, d in per.items():
        gl = gold[u]; fe[u] = next((k for k in range(d['m']) if gl['include'][k] and not gl['correct'][k]), -1)
    wrong = [u for u in per if fe[u] >= 0]; clean = [u for u in per if fe[u] < 0]
    groups = np.array([per[u]['problem'] for u in wrong])
    res = dict(n_wrong=len(wrong), n_clean=len(clean))
    for R in ('R0', 'R1_SML', 'R1_SML_anchorG', 'R1_SML_truncdrop', 'R1'):
        hit = np.array([fl[u][R] == fe[u] for u in wrong], float)
        bef = np.array([fl[u][R] < fe[u] for u in wrong], float)
        res[R] = dict(hit1=float(hit.mean()), before_origin=float(bef.mean()),
                      by_subset={s: float(hit[[per[u]['subset'] == s for u in wrong]].mean())
                                 for s in sorted({per[u]['subset'] for u in wrong})})
    h0 = np.array([fl[u]['R0'] == fe[u] for u in wrong], float)
    for R in ('R1_SML', 'R1_SML_anchorG', 'R1_SML_truncdrop', 'R1'):
        h = np.array([fl[u][R] == fe[u] for u in wrong], float)
        res[R]['diff_vs_R0'] = float((h - h0).mean()); res[R]['ci95'] = boot_ci(h - h0, groups)
    s = res['R1_SML']
    res['GO'] = dict(hit_ge_042=s['hit1'] >= 0.42, ci_low_gt_0=s['ci95'][0] > 0, before_le_010=s['before_origin'] <= 0.10)
    res['GO']['all'] = all(res['GO'].values())
    res['stage1_recall'] = float(np.mean([fe[u] in [x['c'] for x in per[u]['items']] for u in wrong]))
    res['fallback_allJ_le0'] = {sub: float(np.mean([fl[u]['allJneg'] for u in wrong if per[u]['subset'] == sub]))
                                for sub in sorted({per[u]['subset'] for u in per})}
    res['q0_by_subset'] = {sub: dict(mean=float(np.mean([per[u]['q'][0] for u in per if per[u]['subset'] == sub])),
                                     share_q0_eq1=float(np.mean([per[u]['q'][0] == 1 for u in per if per[u]['subset'] == sub])))
                           for sub in sorted({per[u]['subset'] for u in per})}
    res['trunc_by_subset'] = {sub: float(np.mean([v for u in per if per[u]['subset'] == sub for v in per[u]['trunc'].values()]))
                              for sub in sorted({per[u]['subset'] for u in per})}
    mj_w = [fl[u]['maxJ'] for u in wrong if np.isfinite(fl[u]['maxJ'])]; mj_c = [fl[u]['maxJ'] for u in clean if np.isfinite(fl[u]['maxJ'])]
    res['answer_auc_maxJ_wrong_vs_clean'] = auc(mj_w, mj_c)
    res['answer_auc_q0_clean_vs_wrong'] = auc([per[u]['q'][0] for u in clean], [per[u]['q'][0] for u in wrong])
    res['clean_maxJ_mean'] = float(np.mean(mj_c)); res['wrong_maxJ_mean'] = float(np.mean(mj_w))
    res['R1_top3_coverage'] = float(np.mean([fl[u]['top3_cov'] / fl[u]['n_top3'] for u in per]))
    res['a_orig_reader'] = int(sum(per[u]['source'] == 'reader' for u in per))
    # per-view hit@1 inside the candidate set (descriptive)
    for v in ('G', 'J', 'V2', 'V3'):
        sg = info['signs'][v]
        hv = [min([x for x in per[u]['items'] if x['ok']], key=lambda x: (-sg * (x[v] if np.isfinite(x[v]) else -1e9), x['c']))['c'] == fe[u]
              for u in wrong if any(x['ok'] for x in per[u]['items'])]
        res[f'hit1_view_{v}_within_candidates'] = float(np.mean(hv))
    return res, fe


def main():
    summ = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    rows = {json.loads(l)['uid']: json.loads(l) for l in open(HERE.parent / 'stage0/gen_input_pbdev.jsonl', encoding='utf-8')}
    Gz = np.load(HERE.parent / 'stage0/G_syncal_pbdev.npz')
    per = label_free(summ, rows, Gz)
    info = fit_sml(per); info_anchor = fit_sml(per, anchor=True, key='sml_anchor'); info['anchorG_arm'] = info_anchor
    info['truncdrop_arm'] = fit_sml(per, key='sml_td', jkey='Jd')
    fl = flags(per)
    json.dump(dict(info=info, flags=fl), open(out / 'LABEL_FREE.json', 'w'), indent=1, default=float)
    print('SML', json.dumps(info, indent=1, default=float))
    res, fe = evaluate(per, fl, info)
    json.dump(dict(info=info, results=res), open(out / 'RESULTS.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()

"""LABEL-FREE part (agentS2). Builds the matched-prefix pseudo-benchmark, scores it with the frozen pipeline, chooses the
gate parameter of each variant on the pseudo-benchmark and applies the rule to the real dev answers.
No gold label (Cd.lab, Cd.err, Cd.y_ans, wrong_step, clean_step, keep, cls) is read in this file.

Pseudo pair (one per dev V3 / V4 child with local error step k >= 1):
  pseudo-clean = parent steps 0..k (real text);  pseudo-wrong = child steps 0..k (step k corrupted; first error = k).
  Same length k+1, identical telemetry before k except realized_z (per-answer z of the FULL answer), which is re-standardised
  inside the prefix (population sd; sd 0 -> 0) so a prefix is processed as a real answer of that length would be.
Pipeline (frozen, fitted on the real dev pool by load_dev): R0 per-answer z -> s = X @ W (method-of-record L-SML linear map)
  -> GAP flags; answer score = AnswerModel(dev pool).score(feats(M = 1)); step global score sg = RankGauss(dev pool) @ Wg.
"""
import sys, json, numpy as np
WS = '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws'
sys.path.insert(0, f'{WS}/agentX1')
from common import load_dev, RA, L, S, D, WDIR
OUT = f'{WS}/agentS2/out'
ONE = np.ones(16)
ALPHAS = np.round(np.arange(0, 1.0001, .01), 2)
MIN_STRAT = 30


def prefix_pool(items, bench):
    """items: list of (pool, answer index, last step index e). Returns a Pool of the prefixes 0..e."""
    P = D.Pool(); P.bench, P.V = bench, 'PSEUDO'
    rows = [np.arange(p.off[j], p.off[j] + e + 1) for p, j, e in items]
    for k in ('top', 'hard', 'step5', 'act', 'ntok', 'pos', 'nonempty'):
        P.__dict__[k] = np.concatenate([getattr(p, k)[r] for (p, _, _), r in zip(items, rows)])
    for k in ('uids', 'group', 'side', 'parent'):
        P.__dict__[k] = np.array([getattr(p, k)[j] for p, j, _ in items])
    P.off = np.r_[0, np.cumsum([len(r) for r in rows])].astype(np.int64)
    return P


def rez11(raw, off):
    """Re-standardise realized_z (column 11) inside each (prefix) answer, nan-aware, population sd."""
    raw = raw.copy()
    for a, b in zip(off[:-1], off[1:]):
        v = raw[a:b, 11]; m = np.isfinite(v)
        if not m.any(): continue
        mu = v[m].mean(); sd = v[m].std()
        raw[a:b, 11] = np.where(m, (v - mu) / sd if sd > 1e-12 else 0., v)
    return raw


def pipeline(P, B):
    raw = rez11(D.readout(P), P.off)
    X = L.r0_cols(raw, P.act, P.off); W = np.asarray(B['ev0']['W'], float)
    s = X @ W; f = L.gap_flags(s, P.off)
    FC, _, _, sg = RA.feats(B['AM'], P, raw, ONE)
    return dict(s=s, f=f, sA=B['AM'].score(FC), sg=sg)


def subset_of(uids):
    return np.array([u.rsplit('-', 1)[0] for u in uids])


def pseudo_metric(bench, flags, off, kerr, sub):
    """kerr: pseudo first-error step (local) per answer, -1 = pseudo-clean."""
    if bench == 'processbench':
        return L.pb_metrics(L.pb_predict(flags, off), kerr, sub)['average F1']
    err = np.zeros(off[-1], bool); w = kerr >= 0; err[off[:-1][w] + kerr[w]] = True
    return L.prmscore(err, flags, np.ones(off[-1], bool), off)


def strata(n, edges):
    return np.searchsorted(edges, n)


def strat_thresholds(score_clean, st_clean, alpha, nS):
    """t_s = (1 - alpha) quantile of pseudo-clean answer scores in stratum s; if < MIN_STRAT pseudo-clean answers,
    pool downward strata s-1, s-2, ... until >= MIN_STRAT. alpha = 1 -> -inf (open all), alpha = 0 -> max (open none
    above the max)."""
    t = np.zeros(nS)
    for s in range(nS):
        lo = s; m = st_clean == s
        while m.sum() < MIN_STRAT and lo > 0:
            lo -= 1; m = (st_clean >= lo) & (st_clean <= s)
        v = score_clean[m]
        t[s] = -np.inf if alpha >= 1 else (np.max(v) if alpha <= 0 else np.quantile(v, 1 - alpha))
    return t


def main():
    split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
    RES = {}
    for bench in ('processbench', 'prmbench'):
        B = load_dev(bench, draws=10)
        Cd, s0, f0, sC, sgC = B['Cd'], B['s0'], B['f0'], B['sC'], B['sgC']
        nC = np.diff(Cd.off); edges = np.quantile(nC, [.2, .4, .6, .8]); nS = 5
        # sanity: linear map reproduces s0; sg orientation (label-free)
        X0 = L.r0_cols(B['rawC'], Cd.act, Cd.off)
        assert np.allclose(X0 @ np.asarray(B['ev0']['W']), s0, atol=1e-9)
        rho_sg = float(np.corrcoef(sgC, s0)[0, 1])
        sg_sign = 1. if rho_sg >= 0 else -1.
        # parent first GAP flag (full real answer) for variant B filter
        first_flag = L.pb_predict(f0, Cd.off)
        items_c, items_w, kk, fam, keepB = [], [], [], [], []
        for V in ('V3', 'V4'):
            P = D.load_pool(WDIR, bench, V, split); P = P.subset(P.side == 'dev'); P, drop = RA.aligned(P, Cd)
            assert drop == 0
            pj = RA.parent_index(P, Cd)
            for j in range(P.n):
                k = int(P.k[j])
                if k < 1: continue
                items_c.append((Cd, pj[j], k)); items_w.append((P, j, k)); kk.append(k); fam.append(V)
                keepB.append(first_flag[pj[j]] > k)
        kk = np.array(kk); fam = np.array(fam); keepB = np.array(keepB)
        Pc = prefix_pool(items_c, bench); Pw = prefix_pool(items_w, bench)
        rc, rw = pipeline(Pc, B), pipeline(Pw, B)
        npair = len(kk)
        # pseudo-benchmark arrays (clean answers first, then wrong answers)
        off = np.r_[0, np.cumsum(np.r_[kk + 1, kk + 1])].astype(np.int64)
        f = np.r_[rc['f'], rw['f']]; sA = np.r_[rc['sA'], rw['sA']]; sg = sg_sign * np.r_[rc['sg'], rw['sg']]
        kerr = np.r_[np.full(npair, -1), kk]; sub = subset_of(np.r_[Pc.uids, Pw.uids]); m_len = np.r_[kk + 1, kk + 1]
        stP = strata(m_len, edges); isw = kerr >= 0
        pairB = np.r_[keepB, keepB]
        out = dict(n_pairs=int(npair), n_pairs_by_family={V: int((fam == V).sum()) for V in ('V3', 'V4')},
                   n_pairs_variantB=int(keepB.sum()), prefix_len_mean=float(np.mean(kk + 1)), real_n_mean=float(nC.mean()),
                   real_n_edges=edges.tolist(), pseudo_strata_counts=np.bincount(stP[:npair], minlength=nS).tolist(),
                   pseudo_strata_counts_B=np.bincount(stP[:npair][keepB], minlength=nS).tolist(), sg_vs_s0_corr=rho_sg,
                   # label-free pseudo diagnostics
                   pseudo_wrong_hit_rate_gap=float(np.mean(L.pb_predict(rw['f'], Pw.off) == kk)),
                   pseudo_wrong_any_flag_at_k=float(np.mean(rw['f'][Pw.off[:-1] + kk])),
                   pseudo_auc_answer_score=L.auroc(isw, sA), pseudo_auc_answer_score_B=L.auroc(isw[pairB], sA[pairB]))
        # ---------------- variant A / B: answer gate, stratified (1 - alpha) quantile of pseudo-clean answer score
        rule = {}
        for name, msk in (('A', np.ones(2 * npair, bool)), ('B', pairB)):
            idx = np.flatnonzero(msk); offm = np.r_[0, np.cumsum(m_len[idx])].astype(np.int64)
            rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
            curve = []
            for al in ALPHAS:
                t = strat_thresholds(sA[idx][~isw[idx]], stP[idx][~isw[idx]], al, nS)
                op = sA[idx] > t[stP[idx]]
                fl = f[rows] & L.expand(op, offm)
                curve.append(pseudo_metric(bench, fl, offm, kerr[idx], sub[idx]))
            curve = np.array(curve); best = ALPHAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max()
            t = strat_thresholds(sA[idx][~isw[idx]], stP[idx][~isw[idx]], best, nS)
            op_real = sC > t[strata(nC, edges)]
            rule[name] = dict(alpha=float(best), pseudo_metric_max=float(curve.max()), pseudo_metric_open_all=float(curve[-1]),
                              thresholds=t.tolist(), real_open_share=float(op_real.mean()),
                              real_open_share_by_stratum=[float(op_real[strata(nC, edges) == s].mean()) for s in range(nS)],
                              pseudo_curve=curve.tolist(), real_open=op_real)
        # ---------------- variant C: step gate GAP flag & sg > tau, tau = (1 - beta) quantile of pseudo-clean sg at
        # GAP-flagged pseudo-clean steps (global, absolute)
        refv = sg[:off[npair]][f[:off[npair]]]
        curve = []
        for be in ALPHAS:
            tau = -np.inf if be >= 1 else (np.max(refv) if be <= 0 else np.quantile(refv, 1 - be))
            curve.append(pseudo_metric(bench, f & (sg > tau), off, kerr, sub))
        curve = np.array(curve); best = ALPHAS[np.flatnonzero(curve >= curve.max() - 1e-12)].max()
        tau = -np.inf if best >= 1 else (np.max(refv) if best <= 0 else np.quantile(refv, 1 - best))
        fl_real = f0 & (sg_sign * sgC > tau)
        rule['C'] = dict(beta=float(best), tau=float(tau), sg_sign=sg_sign, pseudo_metric_max=float(curve.max()),
                         pseudo_metric_open_all=float(curve[-1]), pseudo_curve=curve.tolist(),
                         real_zero_flag_share=float(np.mean(np.add.reduceat(fl_real.astype(int), Cd.off[:-1]) == 0)),
                         real_flag_keep_share=float(fl_real.sum() / f0.sum()), real_flags=fl_real)
        out['rules'] = {k: {a: b for a, b in v.items() if a not in ('real_open', 'real_flags')} for k, v in rule.items()}
        RES[bench] = out
        np.savez_compressed(f'{OUT}/RULES_{bench}.npz', uids=Cd.uids, openA=rule['A']['real_open'], openB=rule['B']['real_open'],
                            flagsC=rule['C']['real_flags'], alphas=ALPHAS,
                            pseudo_sA=sA, pseudo_kerr=kerr, pseudo_len=m_len, pseudo_family=np.r_[fam, fam], pseudo_keepB=pairB,
                            pseudo_parent=np.r_[Pc.parent, Pw.parent], pseudo_flags=f, pseudo_sg=sg)
        print(bench, json.dumps({k: v for k, v in out.items() if k != 'rules'}))
        for k, v in out['rules'].items():
            print(' ', k, {a: (np.round(b, 3).tolist() if isinstance(b, (list, float)) and a != 'pseudo_curve' else b) for a, b in v.items() if a != 'pseudo_curve'})
    json.dump(RA.rnd(RES, 5), open(f'{OUT}/PSEUDO_LABELFREE.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

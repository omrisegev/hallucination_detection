"""Q5 review: does C13's better group vote (labelled J up) reach the output? Trace vote -> psi/eta estimate -> weight
-> posterior -> count -> flags for C10 and C13 on the 8 carry cells, with labelled oracle substitutions one link at a
time (diagnostics only; never candidates). Read-only on the repo.
"""
import importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault('COLLECTION_DATA', '/Users/osegev/Desktop/hd_collection_data')
WT = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe')
RR = WT / 'results/rigorous_recipe_v1'
sys.path.insert(0, str(WT)); sys.path.insert(0, str(RR)); sys.path.insert(0, str(RR / 'markov_stage3'))
OUT = Path(__file__).resolve().parent


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


MS3 = _load('rr_ms3_run', RR / 'markov_stage3/run.py')
G, W, E, S8, M, SC = MS3.G, MS3.W, MS3.E, MS3.S8, MS3.M, MS3.SC
REF13 = json.loads((RR / 'group_gap_vote/RESULTS.json').read_text())
CELLS = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]


def stats(c, ans_eval, wk, rank, F):
    wa = E.per_answer_auc(c.err, rank, c.off, wk); wa[~ans_eval] = np.nan
    return wa, E.counts_by_answer(c, F) * ans_eval[:, None]


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    m = keep & np.repeat(ans_eval, np.diff(off))
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    true_prev = float(err[m].mean())
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    out, st = {}, {}
    for name, arm in (('C10', 'C10'), ('C13', 'GV')):
        r = MS3.carry(c, X, ab, arm)
        VG, XG, sp, P, w, rank, k = r['VG'], r['XG'], r['sp'], r['P'], r['w'], r['rank'], r['k']
        st0 = stats(c, ans_eval, wk, rank, r['F0']); pt = S8.point(c, st0)
        ref = REF13[f'{bench}|{prm}|{rep}'][arm]
        assert abs(pt['gap_prmscore'] - ref['gap_prmscore']) < 1e-9 and abs(pt['within_auc'] - ref['within_auc']) < 1e-12
        e = err[m]
        tpr = np.array([(VG[m, j][e] > 0).mean() for j in range(VG.shape[1])])
        fpr = np.array([(VG[m, j][~e] > 0).mean() for j in range(VG.shape[1])])
        w_or = W.lw(tpr, 1 - fpr)
        # oracle substitutions, one link at a time (labelled)
        arms = {}
        arms['carry'] = st0
        rank_or = XG @ w_or                                                  # weights from true TPR/TNR, carry k
        arms['O_w'] = stats(c, ans_eval, wk, rank_or, E.topk_flags(rank_or, off, k))
        P_or = SC.posterior(VG, tpr, 1 - fpr, true_prev)                     # posterior with true params
        k_or = np.rint(np.add.reduceat(P_or, off[:-1])).astype(int)
        arms['O_post'] = stats(c, ans_eval, wk, rank, E.topk_flags(rank, off, k_or))
        P_pi = SC.posterior(VG, sp['psi'], sp['eta'], true_prev)             # only the prevalence fixed
        k_pi = np.rint(np.add.reduceat(P_pi, off[:-1])).astype(int)
        arms['O_pi'] = stats(c, ans_eval, wk, rank, E.topk_flags(rank, off, k_pi))
        arms['O_k'] = stats(c, ans_eval, wk, rank, E.topk_flags(rank, off, tk))   # true count, carry ranking
        arms['O_w_post'] = stats(c, ans_eval, wk, rank_or, E.topk_flags(rank_or, off, k_or))
        kf = lambda F: np.add.reduceat((F & keep).astype(int), off[:-1])
        o = dict(K=int(VG.shape[1]), ag=r['ag'], tpr=tpr.tolist(), fpr=fpr.tolist(), J=(tpr - fpr).tolist(),
                 psi_hat=sp['psi'].tolist(), eta_hat=sp['eta'].tolist(), w_hat=w.tolist(), w_or=w_or.tolist(),
                 prev_hat=float(sp['prevalence']), true_prev=true_prev, vote_rate=(VG[m] > 0).mean(0).tolist(),
                 sumP_over_err=float(P[m].sum() / e.sum()), sumPor_over_err=float(P_or[m].sum() / e.sum()),
                 k_over_err=float(k[ka].sum() / tk[ka].sum()), kor_over_err=float(k_or[ka].sum() / tk[ka].sum()),
                 kpi_over_err=float(k_pi[ka].sum() / tk[ka].sum()))
        o['metrics'] = {a: S8.point(c, s_) for a, s_ in arms.items()}
        # labelled check of the naive-Bayes posterior: mean P on errors vs on valid
        o['P_err'] = float(P[m][e].mean()); o['P_ok'] = float(P[m][~e].mean())
        o['Por_err'] = float(P_or[m][e].mean()); o['Por_ok'] = float(P_or[m][~e].mean())
        # pairwise conditional dependence of the votes given the label (labelled): mean |corr| within class
        def ccorr(mask):
            R = np.corrcoef(VG[m][mask].T); iu = np.triu_indices(len(R), 1); return float(np.nanmean(R[iu]))
        o['cond_corr_err'] = ccorr(e); o['cond_corr_ok'] = ccorr(~e)
        out[name] = o; st[name] = arms
    out['C13_minus_C10'] = {a: S8.boot(c, st['C13'][a], st['C10'][a], Wa) for a in ('carry', 'O_w', 'O_post', 'O_k', 'O_w_post')}
    # one label-free fix candidate: C13 votes for the ranking weights, C10 votes for the count (both carries label-free)
    r10 = MS3.carry(c, X, ab, 'C10'); r13 = MS3.carry(c, X, ab, 'GV')
    hyb = stats(c, ans_eval, wk, r13['rank'], E.topk_flags(r13['rank'], off, r10['k']))
    out['hyb_C13rank_C10k'] = S8.point(c, hyb); out['hyb_minus_C10'] = S8.boot(c, hyb, st['C10']['carry'], Wa)
    return out


def main():
    res = {}
    cells = CELLS if len(sys.argv) == 1 else [tuple(sys.argv[1:4])]
    for b, p, rep in cells:
        t = time.time(); r = res[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(b, p, rep, f'{time.time() - t:.0f}s parity OK', flush=True)
    if len(sys.argv) == 1:
        (OUT / 'CHAIN.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()

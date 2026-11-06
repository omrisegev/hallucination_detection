"""Stage 4 access check: the plug-in objective / isotonic fit use mstep = keep & ans_eval, and PRMBench keep drops the
758 'correct' control answers (benchmark metadata that equals 'no error'). Re-select t for b1h and b2 with ALL steps in
the label-free objective and report the realized PRMScore. Also reports C10's prevalence / count on control answers."""
import importlib.util, sys
import numpy as np
from sklearn.isotonic import IsotonicRegression
sys.dont_write_bytecode = True
RR = '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1'
spec = importlib.util.spec_from_file_location('drv_s4', f'{RR}/stage4_decision/run.py')
S4 = importlib.util.module_from_spec(spec); sys.modules['drv_s4'] = S4; spec.loader.exec_module(S4)
S3, W, E, CAL = S4.S3, S4.W, S4.E, S4.CAL
for prm in ('qwen_prm_7b', 'rlhflow_prm'):
    c, ans_eval, X, ab, wk = W.load('prmbench', prm, 'R1'); off = c.off; n = np.diff(off)
    keep = c.keep.astype(bool)
    r = S3.carry(c, X, ab, 'C10'); rank, P = r['rank'], r['P']
    pos, _ = S4.within_order(rank, off)
    hyb = lambda k: pos < np.repeat(k, n)
    true = lambda F: float(E.official_from_counts((E.counts_by_answer(c, F)).sum(0), 'prmbench'))
    ctrl = ~keep[off[:-1]]
    print(prm, 'carry', round(true(r['F0']), 2), 'mean k on control answers', round(r['k'][ctrl].mean(), 2),
          'on perturbed', round(r['k'][~ctrl].mean(), 2))
    for lab, m in (('keep only (as run)', keep), ('all steps', np.ones(len(keep), bool))):
        g = np.r_[np.unique(np.quantile(P[m], np.linspace(0, 1, 1000))), np.inf]
        rule = lambda t: hyb(np.add.reduceat((P > t).astype(int), off[:-1]))
        pv = [CAL.plug_in(P[m], rule(t)[m]) for t in g]; t = g[int(np.argmax(pv))]
        iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(rank[m], P[m]); q = iso.predict(rank)
        gR = np.r_[np.unique(np.quantile(rank[m], np.linspace(0, 1, 1000))), np.inf]
        pv2 = [CAL.plug_in(q[m], (rank > tt)[m]) for tt in gR]; t2 = gR[int(np.argmax(pv2))]
        print(f'   {lab}: b1h t={t:.4f} PRMScore {true(rule(t)):.2f} | b2 t={t2:.4f} PRMScore {true(rank > t2):.2f}', flush=True)

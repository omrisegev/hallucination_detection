"""Labelled diagnostic: are C10's member flips aligned with the errors? For each flipped member report the
within-answer AUC (mean over answers) and pooled AUC of the column as oriented by C4 (corr with s) and by C10."""
import importlib.util, sys
import numpy as np
sys.dont_write_bytecode = True
RR = '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1'
spec = importlib.util.spec_from_file_location('drv_c10', f'{RR}/orientation_c10/run.py')
R10 = importlib.util.module_from_spec(spec); sys.modules['drv_c10'] = R10; spec.loader.exec_module(R10)
W, C, E = R10.W, R10.C, R10.E
names = None
cells = [('prmbench', p, 'R1') for p in ('qwen_prm_7b', 'qwen_prm_72b', 'rlhflow_prm')] + \
        [('socratic', p, 'R0') for p in ('qwen_prm_7b', 'rlhflow_prm')]
for b, p, rep in cells:
    c, ans_eval, X, ab, wk = W.load(b, p, rep)
    if b == 'prmbench' and names is None:
        names = C.Cell(p).names16
    r = R10.method_c10(c, X, ab, flip=True)
    s = r['s']; err = c.err.astype(bool); keep = c.keep.astype(bool)
    for gk, gi in r['groups'].items():
        for col in gi.get('flipped', []):
            x = X[:, col]
            x4 = x if np.corrcoef(x, s)[0, 1] >= 0 else -x
            wa = np.nanmean(E.per_answer_auc(err, x4, c.off, wk))
            pa = E.auc(err[keep], x4[keep])
            others = [j for j in gi['cols'] if j != col]
            wo = [round(float(np.nanmean(E.per_answer_auc(err, (X[:, j] if np.corrcoef(X[:, j], s)[0, 1] >= 0 else -X[:, j]), c.off, wk))), 3) for j in others]
            print(f'{b} {p} {rep} group {gk} cols {gi["cols"]} flipped col {col} ({names[col - 2] if names else col}): '
                  f'C4 orientation within-AUC {wa:.3f} pooled {pa:.3f} -> C10 orientation within {1 - wa:.3f}; '
                  f'other members (C4=C10 orientation) within-AUC {wo}', flush=True)

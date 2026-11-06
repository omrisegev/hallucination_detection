import importlib.util, sys
import numpy as np
sys.dont_write_bytecode = True
RR = '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1'
s_ = importlib.util.spec_from_file_location('rr_c10_run', f'{RR}/orientation_c10/run.py')
R10 = importlib.util.module_from_spec(s_); sys.modules['rr_c10_run'] = R10; s_.loader.exec_module(R10)
C, W, E, M = R10.C, R10.W, R10.E, R10.M
for b, p, rep in [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]:
    c, ans_eval, X, ab, wk = W.load(b, p, rep)
    s, g, d = C.lsml(X, X[:, 0])
    if b == 'prmbench' and p == M.PRMS[0]: print('d keys', list(d.keys()))
    Xs = (X - X.mean(0)) / X.std(0)
    # weights of s on standardized columns by least squares (s is presumably linear in the columns)
    w, res, *_ = np.linalg.lstsq(Xs, s - s.mean(), rcond=None)
    r2 = 1 - np.sum((s - s.mean() - Xs @ w) ** 2) / np.sum((s - s.mean()) ** 2)
    diff = []
    for j in range(1, X.shape[1]):
        c_full = np.corrcoef(X[:, j], s)[0, 1]
        sl = s - w[j] * Xs[:, j]
        c_loo = np.corrcoef(X[:, j], sl)[0, 1]
        mates = [i for i in range(X.shape[1]) if g[i] == g[j] and i != j]
        sx = s - Xs[:, [j] + mates] @ w[[j] + mates]
        c_xg = np.corrcoef(X[:, j], sx)[0, 1]
        if np.sign(c_full) != np.sign(c_loo) or np.sign(c_full) != np.sign(c_xg):
            diff.append((j, round(c_full, 3), round(c_loo, 3), round(c_xg, 3)))
    print(b, p, rep, 'linear R2 %.4f' % r2, 'sign disagreements (j, corr s, corr s-self, corr s-own-group):', diff, flush=True)

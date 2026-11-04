"""Position check of the one donor arm that beat C10 (Socratic Qwen-72B, S1-KS-don): mean within-answer corr of
its ranking with relative position, versus C10's ranking and the pure-position score. Label-free quantity."""
import pickle, sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import cc, selfsup as S
for prm in cc.M.PRMS:
    dt = pickle.load(open(HERE / f'cache/socratic_{prm}.pkl', 'rb')); dd = pickle.load(open(HERE / f'cache/prmbench_{prm}.pkl', 'rb'))
    R = S.rule_ks(dd); V = S.votes_from_rule(dt, R, None)
    f = cc.G12.fit_from_votes(dt['c'], dt['Xo'], dt['g'], V)
    _, _, A = S.blocks(dt); rel = dt['relpos']
    wc = lambda s: float(np.nanmean([np.corrcoef(s[i], rel[i])[0, 1] for _, _, i in A if len(i) >= 4]))
    print(prm, 'within-corr with position: donor-KS rank', round(wc(f['rank']), 3), ' C10 rank', round(wc(dt['f10']['rank']), 3))

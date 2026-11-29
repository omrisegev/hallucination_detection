from common import *
from analyse_helpers import within_auc
cache = pickle.load(open(OUT / 'cache.pkl', 'rb'))
SEL = json.load(open(EXP / 'SELECTION.json')); SG = np.array(SEL['sign']); N16 = L.N16
A = json.load(open(OUT / 'ANALYSIS.json')); res = {}
for bench, side, P, edges in pools():
    key = f'{bench}/{side}'; res[key] = {}
    m = 'all' if bench == 'processbench' else 'prior'
    for arm in ARMS:
        X = cache[bench, side, arm]['X']; ch = A[key][arm]['channels']
        w = np.array([within_auc(X[:, j], P, m) for j in range(11)])
        o = lambda v: (np.asarray(v) - .5) * SG + .5
        raw = o([ch[n]['auc_raw_strat'] for n in N16[:11]]); r0 = o([ch[n]['auc_r0_strat'] for n in N16[:11]]); wo = o(w)
        res[key][arm] = dict(raw_strat=raw.tolist(), r0_strat=r0.tolist(), r0_within=wo.tolist())
        print(key, arm, 'mean11 raw_strat %.3f r0_strat %.3f r0_within %.3f' % (raw.mean(), r0.mean(), wo.mean()),
              '| strong6 within %.3f weak5 within %.3f' % (wo[:6].mean(), wo[6:].mean()))
    if side == 'test':
        for arm in ('global', 'per_channel'):
            print('  top changed clean-step Spearman pairs', arm, [(round(d, 2), a, b, round(x, 2), round(y, 2)) for d, a, b, x, y in A[key][arm]['corr']['top_changed_clean_pairs'][:5]])
json.dump(res, open(OUT / 'ANALYSIS4.json', 'w'), indent=1)

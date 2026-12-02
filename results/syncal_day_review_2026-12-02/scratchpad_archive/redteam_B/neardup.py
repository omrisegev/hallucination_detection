"""Near-duplicate ProcessBench questions across dev/test: alnum-normalized 8-char shingles, Jaccard via inverted index,
then token-level check of the best pairs. Also the effect of the affected test answers on the headline delta."""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
A = {r['uid']: r for r in json.loads((ROOT / 'results/prm_boost_processbench_v1/inputs/answers.json').read_text())}
G = {r['uid']: r for r in json.loads((ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json').read_text())}
S = json.loads((ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json').read_text())['processbench']
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')


def norm(t):
    t = t.lower()
    t = re.sub(r'\\(left|right|mathrm|text|operatorname|displaystyle|quad|qquad|,|;|!)', '', t)
    t = t.replace('\\rightarrow', '\\to').replace('\\leqslant', '\\le').replace('\\leq', '\\le').replace('\\geqslant', '\\ge').replace('\\geq', '\\ge')
    return re.sub(r'[^a-z0-9]', '', t)


def shingles(t, k=8):
    return {t[i:i + k] for i in range(max(len(t) - k + 1, 1))}


dev = [u for u, (g, s) in S.items() if s == 'dev']
test = [u for u, (g, s) in S.items() if s == 'test']
# one representative text per group
rep = {}
for u in dev + test:
    rep.setdefault((S[u][1], S[u][0]), norm(A[u]['question']))
dgroups = [k for k in rep if k[0] == 'dev']; tgroups = [k for k in rep if k[0] == 'test']
sh = {k: shingles(rep[k]) for k in rep}
inv = defaultdict(list)
for k in dgroups:
    for s in sh[k]:
        inv[s].append(k)
pairs = []
for t in tgroups:
    cnt = defaultdict(int)
    for s in sh[t]:
        for d in inv.get(s, ()):
            cnt[d] += 1
    for d, c in cnt.items():
        j = c / (len(sh[t]) + len(sh[d]) - c)
        if j >= 0.5:
            pairs.append((j, d[1], t[1]))
pairs.sort(reverse=True)
print('dev groups', len(dgroups), 'test groups', len(tgroups), 'pairs with shingle Jaccard >= 0.5:', len(pairs))
for j, d, t in pairs[:40]:
    du = [u for u in dev if S[u][0] == d]; tu = [u for u in test if S[u][0] == t]
    print(f'  J={j:.3f} dev {du[:3]} test {tu[:4]} (n test answers {len(tu)})')
for thr in (0.95, 0.9, 0.8, 0.7):
    sel = [p for p in pairs if p[0] >= thr]
    nt = sum(sum(1 for u in test if S[u][0] == t) for _, _, t in {(0, 0, p[2]) for p in sel})
    print(f'Jaccard >= {thr}: {len(sel)} pairs, {len({p[2] for p in sel})} test groups, {nt} test answers')

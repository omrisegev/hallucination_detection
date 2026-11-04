import sys, numpy as np
sys.path.insert(0, '/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe')
from spectral_utils.binary_view_estimation import spectral_binary
rng = np.random.default_rng(0)
nA, m, mu = 4000, 6, 1.2
n_a = rng.integers(4, 16, nA); off = np.r_[0, np.cumsum(n_a)]; aid = np.repeat(np.arange(nA), n_a)
pa = rng.beta(1.2, 6, nA); y = rng.random(off[-1]) < pa[aid]
X = y[:, None] * mu + rng.normal(size=(off[-1], m))       # exact CI given y, no answer effect
def az(X, center_only=False):
    out = np.empty_like(X)
    for a, b in zip(off[:-1], off[1:]):
        v = X[a:b] - X[a:b].mean(0); out[a:b] = v if center_only else v / np.maximum(X[a:b].std(0), 1e-8)
    return out / (out.std(0) if center_only else 1)
print('true prev', round(y.mean(), 3))
for name, R in (('raw global', X), ('answer-z', az(X)), ('answer-centered', az(X, True))):
    row = []
    for q in (.5, .6, .7, .8, .9):
        V = np.where(R > np.quantile(R, q, axis=0), 1., -1.); row.append(round(float(spectral_binary(V, 0)['prevalence']), 3))
    print(f'{name:16s}', row)

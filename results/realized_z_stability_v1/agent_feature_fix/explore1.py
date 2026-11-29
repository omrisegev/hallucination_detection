from common import *
from scipy.stats import spearmanr
D = load_all()
for key, (P, e) in D.items():
    if key[2] != 'dev' and key[1] != 'C': continue
    n = np.maximum(P.ntok, 1).astype(float)
    ms, mH, mVE = P.hard[:, 2, 1], P.hard[:, 0, 1], P.hard[:, 1, 1]
    zr = np.sqrt(n) * (ms - mH) / np.sqrt(mVE + .01)
    rz = P.step5[:, 0]
    a = answer_index(P); ok = np.isfinite(zr) & (P.pos > 0)
    zz = L.answer_z_masked(np.nan_to_num(zr), P.off, ok)
    rr = L.answer_z_masked(rz, P.off, ok)
    print(key, P.n, 'steps', P.off[-1], 'ntok med', np.median(P.ntok), 'frac<=48', np.mean(P.ntok <= 48),
          'corr rec', round(np.corrcoef(zz[ok], rr[ok])[0, 1], 3), 'mean excess', round(np.nanmean(ms - mH), 3),
          'frac neg mean excess', round(np.nanmean(ms - mH < 0), 3))

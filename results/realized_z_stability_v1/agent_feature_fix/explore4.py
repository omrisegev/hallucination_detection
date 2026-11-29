from common import *
import transforms as T
from scipy.stats import spearmanr
D = load_all()
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; fw = first_wrong(P); a = answer_index(P); clean = (fw[a] < 0) | (P.pos < fw[a])
    raw = SD.readout(P); X = L.r0_cols(raw, P.act, P.off)
    idx = [0, 1, 2, 11, 12, 4]; nm = ['H1', 'VE1', 'cs', 'rz', 'rd', 'tail']
    C = np.corrcoef(X[clean][:, idx].T)
    print(bench, 'clean-step corr of R0 cols', nm); print(np.round(C, 2))
    Xp = X.copy()
    for j in (2, 11, 12): Xp[:, j] = T.pos_center(raw[:, j], P)
    C2 = np.corrcoef(Xp[clean][:, idx].T); print(' after pos-centering cs/rz/rd'); print(np.round(C2, 2))

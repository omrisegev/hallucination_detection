"""Stage 7: how a channel's head-2 weight depends on its group (PB dev, original matrix, no labels).

L-SML weight of channel i in group g:  W_i = c_g * w_{g,i}
  w_g = leading eigenvector (unit L2 norm, majority-positive sign) of the zero-diagonal within-group covariance;
        a singleton has w_g = 1, so its virtual classifier is the channel itself;
  c   = leading eigenvector (unit L2 norm) of the zero-diagonal covariance of the virtual classifiers xi_g = X_g w_g.
This script prints C = cov(xi) and c for SynCal's partition and for the K=4 partition the bootstrap prefers, and the
covariance of col 9 with each virtual classifier, to show why col 9's weight drops ~5x when it joins the change group.
"""
import numpy as np
from scipy.linalg import eigh

import ps_common as P

PARTS = {'syncal_K6': [[0, 3], [1, 4, 5], [2, 11, 12], [6, 7, 8, 10], [9], [13, 14, 15]],
         'K4': [[0, 1, 3, 4, 5], [2, 11, 12], [6, 7, 8, 9, 10], [13, 14, 15]]}


def main():
    dv = P.load_dev('processbench')
    x2 = dv.z['head2_input']
    s1 = P.head1_score(dv.raw, dv.act, dv.off)
    out = {}
    for name, part in PARTS.items():
        c = P.part_to_c(P.canon(part))
        fit = P.head2_fit(x2, s1, groups=c)
        xis, labels = [], []
        for idx, w in zip(fit.groups, fit.within):
            xis.append(x2[:, idx] @ np.asarray(w)); labels.append(idx)
        Xi = np.column_stack(xis)
        C = np.cov(Xi.T)
        Coff = C - np.diag(np.diag(C))
        lam, vec = eigh(Coff)
        v = vec[:, -1] * (1 if (vec[:, -1] > 0).sum() >= len(vec) / 2 else -1)
        cov9 = [float(np.cov(x2[:, 9], xi)[0, 1]) for xi in xis]
        out[name] = dict(groups=labels, var_xi=np.diag(C).round(3).tolist(), C_off=Coff.round(3).tolist(),
                         cross_eigvec=v.round(3).tolist(), cross_from_fit=np.round(fit.cross, 3).tolist(),
                         within=[np.round(w, 3).tolist() for w in fit.within], w9=float(fit.w2[9]),
                         w10=float(fit.w2[10]), cov_col9_with_xi=np.round(cov9, 3).tolist(), lam=lam.round(3).tolist())
        print('==', name, 'groups', labels)
        print('   var(xi)', out[name]['var_xi'])
        print('   C_off'); [print('     ', row) for row in out[name]['C_off']]
        print('   cross eigvec', out[name]['cross_eigvec'], 'fit cross', out[name]['cross_from_fit'],
              'eigvals', out[name]['lam'])
        print('   within', out[name]['within'])
        print('   W9 %.3f W10 %.3f' % (fit.w2[9], fit.w2[10]), 'cov(col9, xi_g)', out[name]['cov_col9_with_xi'])
    P.save(P.OUT / 'weights_mechanics.json', out)


if __name__ == '__main__':
    main()

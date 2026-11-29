from common import *
D = load_all()
for bench in ('processbench', 'prmbench'):
    P, e = D[bench, 'C', 'dev']; fw = first_wrong(P)
    print(bench, 'first-error pos dist', np.bincount(np.minimum(fw[fw >= 0], 9)) / (fw >= 0).sum(), 'n steps med', np.median(np.diff(P.off)))
    a = answer_index(P); clean = (fw[a] < 0) | (P.pos < fw[a])
    for nm, x in (('cs', P.hard[:, 2, 0]), ('rz', P.step5[:, 0]), ('rd', P.step5[:, 1]), ('H1', P.hard[:, 0, 0])):
        z = L.answer_z_masked(x, P.off, np.ones(len(x), bool))
        mp = [round(z[clean & (P.pos == j)].mean(), 2) for j in range(8)]
        me = [round(z[(fw[a] == P.pos) & (P.pos == j)].mean(), 2) for j in range(8)]
        print(' ', nm, 'clean z by pos', mp, '| err z by pos', me)

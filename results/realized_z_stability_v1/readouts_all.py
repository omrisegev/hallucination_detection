import numpy as np
from fast import wauc, get
from pm import pm_auc
D=get(); d0=D['PB']
print(f'{"channel":18s} {"readout":10s} within PB|PRMB   PM PB|PRMB')
for c in d0['cn']:
    for r in ['top10','median','mean','p90']:
        o=[]
        for d in D.values():
            x=d['R'][:,d['cn'].index(c),d['rn'].index(r)]
            o.append((wauc(d['err'],x,d['off'],d['keep']),pm_auc(d,x)))
        print(f'{c:18s} {r:10s} {o[0][0]:.3f}|{o[1][0]:.3f}      {o[0][1]:.3f}|{o[1][1]:.3f}')

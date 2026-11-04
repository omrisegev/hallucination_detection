import sys, importlib.util, numpy as np
from pathlib import Path
REPO=Path('/Users/osegev/Desktop/hallucination_detection'); sys.path.insert(0,str(REPO))
spec=importlib.util.spec_from_file_location('hmmrun',REPO/'results/hmm_fill_v1/run.py')
Hr=importlib.util.module_from_spec(spec); sys.modules['hmmrun']=Hr; spec.loader.exec_module(Hr)
from lagmom import pairs, lagC
M,E,K,S8,RC=Hr.M,Hr.E,Hr.K,Hr.S8,Hr.RC
for bench in sys.argv[1:]:
  for prm in M.PRMS:
    c=E.load(bench,prm); off=c.off
    if bench=='socratic': c.groups=np.array([u.split(':')[-1] for u in c.ids])
    Z=E.channels(c,'N16'); zp=E.answer_z(c.arms[K.prm_arm(c)],off)
    raw=1.-np.load(RC.DATA/f'ABL5_SCORES_{prm}.npz')['reward'] if bench=='prmbench' else c.arms['PRMPROB']
    X18=np.column_stack([zp,(raw-raw.mean())/raw.std(),Z]); s18,d18=S8.fit(X18,anchor=zp); g18=np.asarray(d18['c'],int)
    V=np.empty((len(zp),18))
    for j in range(18):
        x=X18[:,j]
        if j>1 and np.corrcoef(x,s18)[0,1]<0: x=-x
        V[:,j]=np.where(x>np.quantile(x,.8),1.,-1.)   # GLOBAL threshold, not answer-relative GAP
    V[:,1]=np.where(raw>.5,1.,-1.)
    groups=np.unique(g18[g18>=0])
    VG=np.column_stack([np.where(V[:,g18==g].mean(1)>0,1.,-1.) for g in groups])
    keep=c.keep.astype(bool); sp=M.spectral_binary(VG[keep],anchor=int(np.flatnonzero(groups==g18[0])[0])); pi=float(sp['prevalence'])
    D=2*np.asarray(sp['delta']); mu=VG[keep].mean(0); m=VG.shape[1]; od=~np.eye(m,dtype=bool)
    R=np.outer(D,D)*pi*(1-pi); C0,_=lagC(VG,mu,off,keep,0)
    lA=[float((lagC(VG,mu,off,keep,L)[0]*R).sum()/(R*R).sum()) for L in (1,2,3,4)]
    C1,_=lagC(VG,mu,off,keep,1); lB=float((C1[od]*C0[od]).sum()/(C0[od]**2).sum())
    lAod=float((C1[od]*R[od]).sum()/(R[od]**2).sum())
    b=pi*(1-lB); print(f"{bench} {prm} m={m} spec pi={pi:.3f} | lagA(1..4)="+' '.join(f'{x:+.3f}' for x in lA)+f" | A_offdiag={lAod:+.3f} B={lB:+.3f} -> a={b+lB:.3f} b={b:.3f}")

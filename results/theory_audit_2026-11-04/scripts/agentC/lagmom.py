import sys, importlib.util, numpy as np
from pathlib import Path
REPO=Path('/Users/osegev/Desktop/hallucination_detection'); sys.path.insert(0,str(REPO))
spec=importlib.util.spec_from_file_location('hmmrun',REPO/'results/hmm_fill_v1/run.py')
Hr=importlib.util.module_from_spec(spec); sys.modules['hmmrun']=Hr; spec.loader.exec_module(Hr)
M=Hr.M
def pairs(off,keep,L):
    a=[];b=[]
    for j in range(len(off)-1):
        s,e=off[j],off[j+1]
        for n in range(s,e-L):
            if keep[n] and keep[n+L]: a.append(n); b.append(n+L)
    return np.array(a),np.array(b)
def lagC(V,mu,off,keep,L):
    i,j=pairs(off,keep,L); X=V-mu
    return X[i].T@X[j]/len(i), len(i)
def ab_from(lam,pi): b=pi*(1-lam); return b+lam,b
for bench in sys.argv[1:]:
  for prm in M.PRMS:
    c,s18,VG,sp,prev,p,F=Hr.recipe(bench,prm); off=c.off; keep=c.keep.astype(bool); err=c.err.astype(float)
    # label diagnostic
    i1,j1=pairs(off,keep,1); y0,y1=err[i1],err[j1]
    ta=y1[y0==1].mean(); tb=y1[y0==0].mean(); tpi=err[keep].mean()
    first=off[:-1][keep[off[:-1]]]; tpi1=err[first].mean()
    mu=VG[keep].mean(0) # spectral fit used all rows; use kept
    D=2*np.asarray(sp['delta']); pi=prev
    R=np.outer(D,D)*pi*(1-pi)
    C0,_=lagC(VG,mu,off,keep,0); m=VG.shape[1]; od=~np.eye(m,dtype=bool)
    Cs={L:lagC(VG,mu,off,keep,L)[0] for L in (1,2,3,4)}
    # (A) model-based: lag-L all entries vs R from spectral fit
    lamA={L:float((Cs[L]*R).sum()/(R*R).sum()) for L in Cs}
    # (B) model-free ratio lag1 offdiag vs lag0 offdiag
    lamB=float((Cs[1][od]*C0[od]).sum()/(C0[od]**2).sum())
    # (C) random-effect-robust: differenced ratio
    d12=Cs[1]-Cs[2]; d23=Cs[2]-Cs[3]
    lamC=float((d23*d12).sum()/(d12*d12).sum())
    # (D) within-answer demeaned votes, lag1/lag0
    Vd=VG.copy().astype(float)
    for jj in range(len(off)-1):
        s,e=off[jj],off[jj+1]; kk=keep[s:e]
        if kk.sum()>0: Vd[s:e]-=VG[s:e][kk].mean(0)
    C0d,_=lagC(Vd,0,off,keep,0); C1d,_=lagC(Vd,0,off,keep,1)
    lamD=float((C1d[od]*C0d[od]).sum()/(C0d[od]**2).sum())
    # first-step prevalence from first-step means
    mu1=VG[first].mean(0); mu0g=1-2*np.asarray(sp['eta'])
    pi1=float(np.clip(((mu1-mu0g)*D).sum()/(D*D).sum(),0,1))
    lens=np.diff(off)
    print(f"{bench:8s} {prm:8s} m={m} N={keep.sum()} pairs={len(i1)} medlen={np.median(lens):.0f} | TRUE a={ta:.3f} b={tb:.3f} lam={ta-tb:.3f} pi={tpi:.3f} pi1={tpi1:.3f} | spec pi={pi:.3f} pi1={pi1:.3f}")
    for nm,lam in [('A1',lamA[1]),('B',lamB),('C',lamC),('Dwithin',lamD)]:
        a,b=ab_from(lam,pi); print(f"     {nm:8s} lam={lam:+.3f} -> a={a:.3f} b={b:.3f}")
    print(f"     A lags 1..4: "+' '.join(f'{lamA[L]:+.3f}' for L in lamA)+"   (geometric => lam^L)")
    # true label lag-L autocorr for comparison
    tl=[]
    for L in (1,2,3,4):
        i,j=pairs(off,keep,L); tl.append(np.cov(err[i],err[j])[0,1]/(tpi*(1-tpi)))
    print("     TRUE label lagL corr: "+' '.join(f'{x:+.3f}' for x in tl))

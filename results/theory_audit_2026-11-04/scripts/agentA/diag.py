import sys, numpy as np
from pathlib import Path
R='/Users/osegev/Desktop/hallucination_detection'
sys.path.insert(0, R+'/results/prm_boost_math_rigor_v1'); sys.path.insert(0,R)
import os; os.environ.setdefault('COLLECTION_DATA','/Users/osegev/Desktop/hd_collection_data')
import common as K
E=K.E
from spectral_utils.fusion_utils import detect_dependent_groups, _residual_lsml
from sklearn.metrics import adjusted_rand_score as ari
bench, prm = sys.argv[1], sys.argv[2]
c=E.load(bench,prm); off=c.off
Z=E.channels(c,'N16'); zp=E.answer_z(c.arms[K.prm_arm(c)],off)
if bench=='prmbench':
    A=np.load(Path(os.environ['COLLECTION_DATA'])/'prmbench'/f'ABL5_SCORES_{prm}.npz'); raw=1-A['reward']
else: raw=c.arms['PRMPROB']
X=np.column_stack([zp,(raw-raw.mean())/raw.std(),Z]); n,m=X.shape
names=['zp','raw']+[f'c{j}' for j in range(16)]
na=len(off)-1; print('n steps',n,'answers',na)
Kb,cg,res,S,curve,diag=detect_dependent_groups([X[:,j] for j in range(m)],return_curve=True,return_diag=True)
print('K',Kb,'groups',cg.tolist()); print('curve',[(k,round(r,4)) for k,r,_ in curve]); print(diag)
Rm=np.corrcoef(X.T); print('corr zp-raw',round(Rm[0,1],3))
# answer-level share of variance per view
aid=np.repeat(np.arange(na),np.diff(off))
for j in range(m):
    mu=np.bincount(aid,X[:,j])/np.diff(off)
    bv=np.var(mu[aid]); 
    if j<4 or j%5==0: print(names[j],'between-answer var share',round(bv/X[:,j].var(),3))
# rank-1 fit quality of off-block (between groups) correlations
def rank1_err(M,mask):
    # alternating LS for v v^T on masked entries
    v=np.ones(M.shape[0])*0.3
    for _ in range(500):
        for i in range(len(v)):
            js=np.flatnonzero(mask[i]); 
            if len(js): v[i]=(M[i,js]@v[js])/(v[js]@v[js]+1e-12)
    pred=np.outer(v,v); e=((M-pred)[mask]**2).sum()/ (M[mask]**2).sum(); return e,v
same=(cg[:,None]==cg[None,:]); off_mask=~same
e,voff=rank1_err(Rm,off_mask); print('off-block rank1 rel resid',round(e,3))
print('voff',dict(zip(names,np.round(voff,2))))
# negative off-block entries
print('frac off-block corr <0:',round((Rm[off_mask]<0).mean(),3))
# within-answer vs pooled: answer-demeaned correlation of raw
rawd=X[:,1]-(np.bincount(aid,X[:,1])/np.diff(off))[aid]
print('corr zp-raw(answer-demeaned)',round(np.corrcoef(zp,rawd)[0,1],3))
# bootstrap stability over answers
rng=np.random.default_rng(0); aris=[];Ks=[]
for b in range(int(sys.argv[3]) if len(sys.argv)>3 else 10):
    pick=rng.integers(0,na,na); idx=np.concatenate([np.arange(off[a],off[a+1]) for a in pick])
    kb,cb,_,_=detect_dependent_groups([X[idx,j] for j in range(m)])
    aris.append(ari(cg,cb)); Ks.append(kb)
print('bootstrap K',Ks,'ARI median',round(np.median(aris),3),'min',round(min(aris),3))
# DIAGNOSTIC with labels: class-conditional within-answer
err=c.err.astype(bool); keep=c.keep.astype(bool)
ne=np.add.reduceat(err.astype(int),off[:-1]); print('[label diag] frac answers no error',round((ne==0).mean(),3),'mean err frac',round(err.mean(),3))
# conditional correlation given label among groups (CI check)
for y in (0,1):
    Ry=np.corrcoef(X[err==y].T); print(f'[label diag] y={y} mean |cond corr| off-block',round(np.abs(Ry[off_mask]).mean(),3),'within-block',round(np.abs(Ry[same&~np.eye(m,dtype=bool)]).mean(),3))
# zp class-conditional mean depends on answer error fraction
fr=(ne/np.diff(off))[aid]
for lo,hi in ((0,.15),(.15,.35),(.35,1.01)):
    s=(fr>=lo)&(fr<hi)&err; t=(fr>=lo)&(fr<hi)&~err
    print(f'[label diag] err-frac [{lo},{hi}) mean zp err {zp[s].mean():.2f} ok {zp[t].mean():.2f}; raw err {X[s,1].mean():.2f} ok {X[t,1].mean():.2f}')

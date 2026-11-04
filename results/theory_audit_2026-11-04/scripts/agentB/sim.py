import sys, numpy as np
sys.path.insert(0,'/Users/osegev/Desktop/hallucination_detection')
from spectral_utils.binary_view_estimation import spectral_binary, dawid_skene_binary
def gapk(z):
    m=len(z)
    if m==1: return 1
    zz=np.sort(z)[::-1]; km=min(int(np.ceil(m/2)),m-1); return int(np.argmax(zz[:km]-zz[1:km+1])+1)
rng=np.random.default_rng(0)
def sim(pi,nA=3000,nmean=9,m=5,mu=1.2,cascade=False,shared=0.0):
    V_abs=[];V_gap=[];Y=[];Vgz=[]
    for a in range(nA):
        n=max(2,rng.poisson(nmean))
        if cascade:  # first error then all later steps erroneous with prob .6 (Socratic-like)
            y=np.zeros(n,bool); f=rng.random(n)<pi/2.2
            if f.any():
                t=np.argmax(f); y[t]=True; y[t+1:]=rng.random(n-t-1)<.6
        else: y=rng.random(n)<pi
        c=rng.normal(0,shared,(1,m))  # answer-level offset shared by steps (nuisance)
        X=y[:,None]*mu+rng.normal(size=(n,m))+c
        V_abs.append(X>mu/2+0.0)
        z=(X-X.mean(0))/(X.std(0)+1e-9)
        G=np.zeros((n,m),bool)
        for j in range(m):
            k=gapk(z[:,j]); G[np.argsort(-z[:,j])[:k],j]=True
        V_gap.append(G); Y.append(y)
    Y=np.concatenate(Y)
    out=[f'pi_true {Y.mean():.3f}']
    for nm,Vl in (('abs',V_abs),('gap',V_gap)):
        V=np.where(np.concatenate(Vl),1.,-1.)
        sp=spectral_binary(V,0); ds=dawid_skene_binary(V,0)
        ps=(V[Y]>0).mean(0).mean(); et=(V[~Y]<0).mean(0).mean()
        C1=np.corrcoef(V[Y].T)[np.triu_indices(m,1)].mean(); C0=np.corrcoef(V[~Y].T)[np.triu_indices(m,1)].mean()
        out.append(f'{nm}: flagged {np.mean(V>0):.3f} spec {sp["prevalence"]:.3f} DS {ds["prevalence"]:.3f} psi {ps:.2f} eta {et:.2f} condcorr y1 {C1:+.3f} y0 {C0:+.3f}')
    return ' | '.join(out)
for pi in (.16,.34): print('iid', sim(pi))
print('iid shared offset 0.8', sim(.16,shared=.8)); print('iid shared offset 0.8', sim(.34,shared=.8))
print('cascade', sim(.34,cascade=True)); print('cascade', sim(.16,cascade=True))

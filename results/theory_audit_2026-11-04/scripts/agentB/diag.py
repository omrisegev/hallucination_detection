import sys, numpy as np
sys.path.insert(0, '/Users/osegev/Desktop/hallucination_detection/results/auto18_spectral_v1')
import run as R
CF=R.CF; RC,SC,M,S8,E,K=R.RC,R.SC,R.M,R.S8,R.E,R.K
bench, prm = sys.argv[1], sys.argv[2]
c=E.load(bench,prm); off=c.off
if bench=='socratic': c.groups=np.array([u.split(':')[-1] for u in c.ids])
Z=E.channels(c,'N16'); zp=E.answer_z(c.arms[K.prm_arm(c)],off)
if bench=='prmbench':
    A=np.load(RC.DATA/f'ABL5_SCORES_{prm}.npz'); raw=1.-A['reward']
else: raw=c.arms['PRMPROB']
X18=np.column_stack([zp,(raw-raw.mean())/raw.std(),Z])
s18,d=S8.fit(X18,anchor=zp); g=np.asarray(d['c'],int)
V=np.empty((len(zp),18)); Xo=X18.copy()
for j in range(18):
    if j==1: V[:,j]=np.where(raw>.5,1.,-1.); continue
    x=X18[:,j]
    if j>1 and np.corrcoef(x,s18)[0,1]<0: x=-x
    Xo[:,j]=x; V[:,j]=np.where(S8.gap_flags(c,x),1.,-1.)
keep=c.keep.astype(bool); err=c.err.astype(bool)
y=err[keep]; prev_true=y.mean()
n=np.diff(off); ans=np.repeat(np.arange(len(n)),n)
tk=np.add.reduceat((err&keep).astype(int),off[:-1])
print(f'== {bench} {prm}: steps {len(zp)}, answers {len(n)}, mean n {n.mean():.1f}, true prev(keep) {prev_true:.3f}  [DIAGNOSTIC uses labels]')
print('groups',g.tolist())
# GAP vote stats
kg=np.add.reduceat((V[:,0]>0).astype(int),off[:-1]); cap=np.ceil(n/2)
print(f'zp GAP: flagged share {np.mean(V[:,0]>0):.3f}; mean k_gap {kg.mean():.2f} vs true mean errors {tk.mean():.2f}; answers with true k>cap {np.mean(tk>np.minimum(cap,n-1)):.3f}; true k=0 share {np.mean(tk==0):.3f}; share flagged on keep {np.mean(V[keep,0]>0):.3f}')
print('k_gap distribution', np.bincount(kg)[:8], ' true k distribution', np.bincount(tk)[:8])
def rates(v): return (v[keep][y]>0).mean(), (v[keep][~y]<0).mean()
def report(name,VG,anch):
    sp=M.spectral_binary(VG,anchor=anch); p=SC.posterior(VG,sp['psi'],sp['eta'],float(sp['prevalence']))
    ds=M.dawid_skene_binary(VG,anchor=anch)
    ps=np.array([rates(VG[:,k]) for k in range(VG.shape[1])])
    # conditional correlation across views given y
    cc=[]
    for lab in (True,False):
        C=np.corrcoef(VG[keep][y==lab].T); cc.append(np.abs(C[np.triu_indices(len(C),1)]).mean())
    ksum=np.maximum(1,np.rint(np.add.reduceat(p,off[:-1])))
    print(f'{name:12s} spec prev {sp["prevalence"]:.3f} DS prev {ds["prevalence"]:.3f} meanpost {p.mean():.3f} | true psi {np.round(ps[:,0],2)} eta {np.round(ps[:,1],2)} | est psi {np.round(sp["psi"],2)} eta {np.round(sp["eta"],2)} | mean|corr|y=1 {cc[0]:.3f} y=0 {cc[1]:.3f} | k/true {ksum[tk>=0].sum()/tk.sum():.2f}')
    return sp
G=np.unique(g[g>=0]); anch=int(np.flatnonzero(G==g[0])[0])
VG=np.column_stack([np.where(V[:,g==k].mean(1)>0,1.,-1.) for k in G]); report('majority',VG,anch)
# within-group binary SML (Parisi): weights from spectral within group if >=3 members, else majority/tie rule
VS=[]
for k in G:
    idx=np.flatnonzero(g==k)
    if len(idx)>=3:
        sp=M.spectral_binary(V[:,idx],anchor=0); ps_,et_=np.clip(sp['psi'],.02,.98),np.clip(sp['eta'],.02,.98)
        w1=np.log(ps_/(1-et_)); w0=np.log((1-ps_)/et_)
        lo=np.log(sp['prevalence']/(1-sp['prevalence']))+np.where(V[:,idx]>0,w1,w0).sum(1)
        VS.append(np.where(lo>0,1.,-1.))
    else: VS.append(np.where(V[:,idx].mean(1)>0,1.,-1.))
report('withinSML',np.column_stack(VS),anch)
vc=np.asarray(d['virtual_classifiers'],float)
for k in range(vc.shape[1]):
    if np.corrcoef(vc[:,k],s18)[0,1]<0: vc[:,k]=-vc[:,k]
report('sign(virt)',np.where(vc>0,1.,-1.),anch)
report('GAP(virt)',np.column_stack([np.where(S8.gap_flags(c,vc[:,k]),1.,-1.) for k in range(vc.shape[1])]),anch)
# absolute per-step thresholds: benchmark-pooled z of virtual classifier, threshold chosen by DS? use 0 of pooled z after raw-scale; here: top-q pooled with q from spectral itself is circular; use sign of pooled-zscored virtual minus median? report median split for reference
# raw anchor with raw-scale PRM p>.5 as the PRM group view instead of GAP
VA=VG.copy(); VA[:,anch]=V[:,1]; report('maj,PRMabs',VA,anch)
print('raw p>.5 alone: share',np.mean(V[keep,1]>0), 'psi/eta', np.round(rates(V[:,1]),3))
print('all 18 votes:'); report('18 votes',V,0)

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
y=err[keep]; print(bench,prm,'true prev',round(y.mean(),3),'[DIAGNOSTIC]')
G=np.unique(g[g>=0]); anch=int(np.flatnonzero(G==g[0])[0])
def est(VG,a):
    sp=M.spectral_binary(VG,anchor=a); ds=M.dawid_skene_binary(VG,anchor=a); return round(float(sp['prevalence']),3), round(float(ds['prevalence']),3)
# tie rule
VGt=np.column_stack([np.where(V[:,g==k].mean(1)>=0,1.,-1.) for k in G]); print('majority ties->+1', est(VGt,anch))
# random tie break
r=np.random.default_rng(0).random(len(zp))
VGr=np.column_stack([np.where((V[:,g==k].mean(1)>0)|((V[:,g==k].mean(1)==0)&(r<.5)),1.,-1.) for k in G]); print('majority ties random', est(VGr,anch))
for q in (.5,.6,.7,.8):
    VA=np.column_stack([np.where(Xo[:,j]>np.quantile(Xo[:,j],q),1.,-1.) for j in range(18)]); VA[:,1]=V[:,1]
    VGA=np.column_stack([np.where(VA[:,g==k].mean(1)>0,1.,-1.) for k in G])
    vc=np.asarray(d['virtual_classifiers'],float)
    for k in range(vc.shape[1]):
        if np.corrcoef(vc[:,k],s18)[0,1]<0: vc[:,k]=-vc[:,k]
    VV=np.column_stack([np.where(vc[:,k]>np.quantile(vc[:,k],q),1.,-1.) for k in range(vc.shape[1])])
    print(f'pooled q{q}: 18 votes {est(VA,0)}  group-majority {est(VGA,anch)}  virtual>pooled q {est(VV,anch)}')

import numpy as np, sys
B='/Users/osegev/Desktop/hd_collection_data/'
DIG=['digit_alternative','digit_spread','digit_alternative_innovation']
def az(x, off, mask=None):
    out=np.zeros(len(x))
    for a,b in zip(off[:-1],off[1:]):
        m=np.ones(b-a,bool) if mask is None else mask[a:b]
        v=x[a:b][m]
        if len(v)==0: continue
        s=v.std()
        if s>0: out[a:b][m]=(v-v.mean())/s
    return out
for bench,sd in [('socratic','socratic'),('hard2verify','h2v')]:
  for p in ['qwen_prm','qwen_prm_72b','pure_prm','rlhflow_prm']:
    F=np.load(f'{B}c4u_r1_external_inputs_v1/{bench}/{p}/FEATURES.npz',allow_pickle=False)
    R=np.load(f'{B}c4u_r1_external_inputs_v1/{bench}/{p}/REWARDS.npz',allow_pickle=False)
    C=np.load(f'{B}{sd}/SCORES_{p}_CHANNELS.npz',allow_pickle=False)
    S=np.load(f'{B}{sd}/SCORES_{p}.npz',allow_pickle=False)
    off=F['offsets']; names=list(F['names'].astype(str)); V=F['values']; act=F['digit_active']
    lay=(np.array_equal(F['uids'],C['uids']) and np.array_equal(off,C['offsets']) and np.array_equal(F['uids'],S['uids'])
         and np.array_equal(F['nonempty'],S['nonempty']) and np.array_equal(R['uids'],F['uids']) and np.array_equal(R['nonempty_lengths'],F['nonempty_lengths']))
    cn=list(C['channel_names__N16'].astype(str)); Z=C['channels__N16'].astype(float)
    worst=0; flips=[]; miss=[]
    for j,c in enumerate(cn):
        if c not in names: miss.append(c); continue
        x=V[:,names.index(c)]
        z=az(x,off,act[:,DIG.index(c)] if c in DIG else None)
        d=np.abs(z-Z[:,j]).max(); dm=np.abs(-z-Z[:,j]).max()
        if dm<d: flips.append(c); d=dm
        worst=max(worst,d)
    rew=R['rewards'][F['nonempty']]
    pp=S['score__PRMPROB']; r1=np.abs((1-rew)-pp).max(); r2=np.abs(az(1-rew,off)-pp).max()
    fin=np.isfinite(V[:,[names.index(c) for c in cn if c in names]]).all()
    print(f'{bench:11s} {p:13s} N={len(F["uids"]):4d} steps={len(V):5d} layout={lay} N16_maxdiff={worst:.2e} flipped={flips} missing={miss} finite={fin} PRMPROB: 1-r {r1:.1e} az(1-r) {r2:.1e}')

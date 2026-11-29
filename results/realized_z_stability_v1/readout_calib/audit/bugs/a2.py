import json, sys, numpy as np
from sklearn.metrics import roc_auc_score
R='/home/user/hallucination_detection/results'
sys.path.insert(0, R+'/ssl_one_experiment_v1'); sys.path.insert(0, R+'/realized_z_stability_v1/readout_calib')
import ssl_data as SD, ssl_lib as L
from calib import W, GOLD, first_wrong, strata, sauc
SEL=json.load(open(R+'/realized_z_stability_v1/readout_calib/SELECTION.json')); CAL=json.load(open(R+'/realized_z_stability_v1/readout_calib/CALIB.json'))
CANDS=CAL['cands']; per=list(SEL['per_channel_choice'].values()); sign=np.array(SEL['sign'])
split=json.load(open(W/'inputs/SPLIT.json')); gold={g['uid']:g for g in json.load(open(GOLD))}; labels=json.load(open(W/'inputs/prmbench_C_labels.json'))
def sauc2(x,posm,negm,st,min_n=5):
    tot=w=0
    for s in np.unique(st[posm]):
        p=posm&(st==s); q=negm&(st==s)
        if p.sum()<min_n or q.sum()<min_n: continue
        a=roc_auc_score(np.r_[np.ones(p.sum()),np.zeros(q.sum())], np.r_[x[p],x[q]]); tot+=p.sum()*a; w+=p.sum()
    return tot/w
def within(x,P,fw):
    # per erroneous answer: AUC of first-wrong step vs steps before it, averaged (answers with >=1 prior step)
    vals=[]
    for j,(a,b) in enumerate(zip(P.off[:-1],P.off[1:])):
        f=fw[j]
        if f<1: continue
        v=x[a:b]; vals.append(np.mean((v[f]>v[:f])+.5*(v[f]==v[:f])))
    return np.mean(vals), len(vals)
out={}
for bench in ('processbench','prmbench'):
    C=SD.load_pool(W,bench,'C',split,gold,labels)
    edges=np.quantile(np.log(np.maximum(C.ntok,1)),[1/3,2/3])
    P=C.subset(C.side=='test'); fw=first_wrong(P); m=strata(P,fw,edges)
    # independent first-wrong check
    if bench=='processbench':
        fw2=np.array([ (np.flatnonzero(P.wrong_step[a:b])[0] if P.wrong_step[a:b].any() else -1) for a,b in zip(P.off[:-1],P.off[1:])])
    else:
        fw2=np.array([ (np.flatnonzero(P.err[a:b])[0] if P.err[a:b].any() else -1) for a,b in zip(P.off[:-1],P.off[1:])])
    print(bench,'first_wrong match', (fw==fw2).all(), 'n wrong', (fw>=0).sum(), 'n first-wrong at 0', (fw==0).sum(), 'pos steps', m[0].sum(), 'neg', m[1].sum())
    # coverage of strata
    used=0
    for s in np.unique(m[2][m[0]]):
        p=m[0]&(m[2]==s); q=m[1]&(m[2]==s)
        if p.sum()>=5 and q.sum()>=5: used+=p.sum()
    print(' positives used in strata', used, 'of', m[0].sum())
    rows=[]
    for c,t in enumerate(L.TOK11):
        x0=SD.candidate(P,c,'top10'); x1=SD.candidate(P,c,per[c])
        a0=sauc(x0,*m); a1=sauc(x1,*m); b0=sauc2(x0,*m)
        stored=CAL['real'][f'{bench}/test']['auc'][c]
        assert abs(a0-stored[CANDS.index('top10')])<1e-9 and abs(a1-stored[CANDS.index(per[c])])<1e-9
        z0=L.answer_z_masked(x0,P.off,np.ones(len(x0),bool)); z1=L.answer_z_masked(x1,P.off,np.ones(len(x1),bool))
        r0a=sauc(z0,*m); r1a=sauc(z1,*m)
        w0,nw=within(x0,P,fw); w1,_=within(x1,P,fw)
        rho=np.corrcoef(z0,z1)[0,1]
        rows.append((t,per[c],a0,a1,abs(b0-a0),r0a,r1a,w0,w1,rho))
    print(f' {"channel":18s} {"pick":6s} rawSA t10->pick | R0-SA t10->pick | within t10->pick (n={nw}) | corr(z_t10,z_pick)  [raw, unoriented]')
    for r in rows: print(f' {r[0]:18s} {r[1]:6s} {r[2]:.3f}->{r[3]:.3f} (sk diff {r[4]:.1e}) | {r[5]:.3f}->{r[6]:.3f} | {r[7]:.3f}->{r[8]:.3f} | {r[9]:.3f}')
    out[bench]=rows
json.dump(out,open('a2.json','w'),indent=1,default=float)

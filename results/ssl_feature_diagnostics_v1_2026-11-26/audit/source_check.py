"""Independent DEV-only top10/normalization/AUC audit from cached step tables.

No worker helper imports, fitting, feature selection or threshold calculation.
This verifies stored top-token aggregation, not token/logit construction.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[2]
CHANNELS={'q15_H1':0,'chosen_surprisal':2,'digit_alternative':13}


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float)
    assert np.isfinite(s).all()
    p,n=int(y.sum()),int((~y).sum())
    return dict(n_positive=p,n_negative=n,AUC=float((rankdata(s)[y].sum()-p*(p+1)/2)/(p*n)) if p and n else None)


def prepare(bench):
    split=json.loads((BASE/'inputs/metadata/SPLIT.json').read_text())[bench]
    source=BASE/f'inputs/steps/STEPS_{bench}_C.npz'
    z=np.load(source,allow_pickle=False)
    off=z['offsets'];uids=z['uids'].astype(str)
    assert len(set(uids))==len(uids) and off[0]==0 and (np.diff(off)>0).all()
    ai=np.array([i for i,u in enumerate(uids) if split[u][1]=='dev'])
    indices=np.concatenate([np.arange(off[i],off[i+1]) for i in ai])
    lens=np.diff(off)[ai]; doff=np.r_[0,np.cumsum(lens)]
    top=z['top'][indices];stored=z['stats'][indices,:,0].astype(float)
    # All current source steps are nonempty; fail if this assumption changes.
    assert z['nonempty'][indices].all(),'New empty-step semantics require explicit audit'
    assert np.all(np.diff(top,axis=2)[np.isfinite(np.diff(top,axis=2))]<=0)
    raw=stored.copy();residual={}
    for name,j in [('q15_H1',0),('chosen_surprisal',2)]:
        # float32 mean matches original source storage; float64 mean bounds rounding.
        vv=top[:,j,:10];nn=np.isfinite(vv).sum(1);assert (nn>0).all()
        val=np.nansum(vv.astype(float),axis=1)/nn
        residual[name]=dict(max_abs_diff_top10_vs_stored=float(np.max(np.abs(val-stored[:,j]))),n_steps=len(val))
        assert np.allclose(val,stored[:,j],atol=1e-6,rtol=1e-6)
    raw=np.column_stack([raw,z['step5'][indices].astype(float)])
    active=np.column_stack([np.ones((len(indices),13),bool),z['digit_active'][indices].astype(bool)])
    assert np.isfinite(raw).all()
    x=np.zeros_like(raw);g=np.zeros_like(raw);diag={}
    for name,j in CHANNELS.items():
        mask=active[:,j];ref=np.sort(raw[mask,j]);assert len(ref)
        mid=(np.searchsorted(ref,raw[mask,j],'left')+np.searchsorted(ref,raw[mask,j],'right'))/2
        prob=np.clip(mid/len(ref),.5/len(ref),1-.5/len(ref));g[mask,j]=ndtri(prob)
        constants=0
        for a,b in zip(doff[:-1],doff[1:]):
            ix=np.flatnonzero(mask[a:b])+a
            if len(ix):
                v=raw[ix,j];sd=v.std()
                if sd<=1e-12:constants+=1
                else:x[ix,j]=(v-v.mean())/sd
        diag[name]=dict(active_steps=int(mask.sum()),inactive_steps=int((~mask).sum()),
            constant_active_answers=constants,n_reference_values=len(ref),
            at_lower_clip=int((prob==.5/len(ref)).sum()),at_upper_clip=int((prob==1-.5/len(ref)).sum()),
            distinct_raw_active=len(np.unique(ref)),distinct_rankgauss_active=len(np.unique(g[mask,j])),
            reference_is_dev_itself=True)
        assert np.array_equal(rankdata(raw[mask,j]),rankdata(g[mask,j]))
    devuids=uids[ai]
    if bench=='processbench':
        gold={r['uid']:r for r in json.loads((ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json').read_text())}
        labels=np.array([gold[u]['label'] for u in devuids]);domains=np.array([gold[u]['subset'] for u in devuids])
        err=np.zeros(len(indices),bool);keep=np.zeros(len(indices),bool)
        for u,k,a,b in zip(devuids,labels,doff[:-1],doff[1:]):
            assert gold[u]['n_steps']==b-a and -1<=k<b-a
            if k<0:keep[a:b]=True
            else:keep[a:a+k+1]=True;err[a+k]=True
    else:
        gold={r['idx']:r for r in json.loads((BASE/'inputs/metadata/prmbench_C_labels.json').read_text())}
        labels=np.full(len(ai),-1);domains=np.array(['prmbench']*len(ai));err=np.zeros(len(indices),bool)
        keep=np.repeat([gold[u]['classification']!='correct' for u in devuids],lens)
        for u,a,b in zip(devuids,doff[:-1],doff[1:]):
            assert gold[u]['n_steps']==b-a
            steps=np.array(gold[u]['error_steps'],int)-1
            assert ((steps>=0)&(steps<b-a)).all()
            err[a+steps]=True
    return dict(uids=devuids,offsets=doff,raw16=raw,X0=x,G16=g,active=active,labels=labels,domains=domains,
                err=err,keep=keep,residual=residual,normalization=diag)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processbench-only',action='store_true',help='Keep the independent PB check separate from the stopped PRMB annotation-bounds audit.')
    args=parser.parse_args()
    sources=[Path(__file__),BASE/'inputs/metadata/SPLIT.json',BASE/'inputs/metadata/prmbench_C_labels.json',
             ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json']
    sources += list((BASE/'inputs/steps').glob('*_C.npz'))
    hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
    output=dict(status='SOURCE CHECK ONLY: fused-score and worker export comparison pending',
        scope='DEV only. Independent top10 aggregation/active-digit normalization; no raw-token entropy or digit-definition rederivation.',
        source_sha256=hashes,benchmarks={})
    for bench in (['processbench'] if args.processbench_only else ['processbench','prmbench']):
        b=prepare(bench);out=dict(n_answers=len(b['uids']),n_steps=len(b['err']),
            aggregation=b['residual'],normalization=b['normalization'],domains={})
        domain_step=np.repeat(b['domains'],np.diff(b['offsets']))
        for domain in sorted(set(b['domains'])):
            am=b['domains']==domain;sm=domain_step==domain
            mask=sm & b['keep'];v=dict(n_answers=int(am.sum()),n_steps=int(sm.sum()),n_labelled_steps=int(mask.sum()),
                n_error_steps=int((mask&b['err']).sum()),channels={})
            if bench=='processbench':
                v.update(n_error_answers=int((am&(b['labels']>=0)).sum()),n_clean_answers=int((am&(b['labels']<0)).sum()),n_step0=int((am&(b['labels']==0)).sum()))
            for name,j in CHANNELS.items():
                c={rep:auc(b['err'][mask],b[rep][mask,j]) for rep in ['raw16','X0','G16']}
                assert abs(c['raw16']['AUC']-c['G16']['AUC'])<1e-12 if j<13 else True
                # Active-only avoids comparing transformed active evidence against inactive zeros.
                m=mask&b['active'][:,j]
                c['active_only']={rep:auc(b['err'][m],b[rep][m,j]) for rep in ['raw16','X0','G16']}
                if c['active_only']['raw16']['AUC'] is not None:
                    assert abs(c['active_only']['raw16']['AUC']-c['active_only']['G16']['AUC'])<1e-12
                av={rep:[] for rep in ['raw16','X0','G16']}
                for i,(a,bb) in enumerate(zip(b['offsets'][:-1],b['offsets'][1:])):
                    if not am[i]:continue
                    m=b['keep'][a:bb] & b['active'][a:bb,j]; yy=b['err'][a:bb][m]
                    if not yy.any() or yy.all():continue
                    for rep in av:av[rep].append(auc(yy,b[rep][a:bb,j][m])['AUC'])
                c['active_within_answer_AUC']={rep:dict(n_answers=len(vals),mean=float(np.mean(vals)) if vals else None) for rep,vals in av.items()}
                if av['raw16']:
                    assert np.allclose(av['raw16'],av['X0'],atol=1e-12,rtol=0)
                    assert np.allclose(av['raw16'],av['G16'],atol=1e-12,rtol=0)
                v['channels'][name]=c
            out['domains'][domain]=v
        output['benchmarks'][bench]=out
    assert hashes=={str(p.relative_to(ROOT)):sha(p) for p in sources}
    with (HERE/'SOURCE_CHECK.json').open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    for bench,b in output['benchmarks'].items():
        print(bench,b['n_answers'],b['n_steps'],{d:{k:v[k] for k in v if k!='channels'} for d,v in b['domains'].items()})


if __name__=='__main__':main()

"""Independent audit of released replay arrays; no worker helper imports."""
from pathlib import Path
import json
import hashlib
import csv
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[2]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def auc(y,x):
    y=np.asarray(y,bool);p=int(y.sum());n=len(y)-p
    return float((rankdata(x)[y].sum()-p*(p+1)/2)/(p*n)) if p and n else None


def mean(v):
    return dict(n=len(v),mean=float(np.mean(v)) if v else None)


def main():
    split=json.loads((BASE/'inputs/metadata/SPLIT.json').read_text())
    gold={r['uid']:r for r in json.loads((ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json').read_text())}
    plabel={r['idx']:r for r in json.loads((BASE/'inputs/metadata/prmbench_C_labels.json').read_text())}
    parity=json.loads((BASE/'replay/PARITY.json').read_text());assert parity['status']=='PASS'
    paths=[Path(__file__),BASE/'replay/PARITY.json',BASE/'replay/MANIFEST.json',
           BASE/'inputs/metadata/SPLIT.json',BASE/'inputs/metadata/prmbench_C_labels.json',
           ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json',
           ROOT/'results/ssl_step_threshold_v1/head_filter_prm_audit_2026-11-26/prm_crossbench/RESULT.json']
    for bench in ['processbench','prmbench']:
        paths += [BASE/f'replay/{bench}_dev.npz',BASE/f'inputs/steps/STEPS_{bench}_C.npz']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    out=dict(status='Replay arithmetic verified; PRMB annotation-bounds finding remains open',
        scope='DEV-only independent audit; no parameter/threshold selection. PRMB metrics conditional on exact frozen in-range np.isin interpretation.',
        source_sha256=hashes,benchmarks={},feature_worker_comparisons=[])
    expected={}
    for bench in ['processbench','prmbench']:
        with np.load(BASE/f'replay/{bench}_dev.npz',allow_pickle=False) as q:d={k:q[k] for k in q.files}
        with np.load(BASE/f'inputs/steps/STEPS_{bench}_C.npz',allow_pickle=False) as q:
            u=q['uids'].astype(str);off=q['offsets'];dev=np.array([i for i,t in enumerate(u) if split[bench][t][1]=='dev'])
            assert np.array_equal(u[dev],d['uids'])
            inds=np.concatenate([np.arange(off[i],off[i+1]) for i in dev])
            assert np.array_equal(np.r_[0,np.cumsum(np.diff(off)[dev])],d['off'])
            assert q['nonempty'][inds].all()
            raw=np.column_stack([q['stats'][inds,:,0],q['step5'][inds]]).astype(float)
            act=q['digit_active'][inds];residual={}
            for j in [0,2]:
                v=q['top'][inds,j,:10].astype(float)
                rebuilt=np.nansum(v,axis=1)/np.isfinite(v).sum(1)
                residual[str(d['names'][j])]=float(np.max(np.abs(rebuilt-raw[:,j])))
                assert np.allclose(rebuilt,raw[:,j],atol=1e-6,rtol=1e-6)
            assert np.array_equal(raw,d['raw']) and np.array_equal(act,d['act'])
        x=np.zeros_like(raw);g=np.zeros_like(raw);norm={}
        for j in range(16):
            active=np.ones(len(raw),bool) if j<13 else act[:,j-13]
            ref=np.sort(raw[active,j]);assert len(ref)
            a0=raw[active,j];r=(np.searchsorted(ref,a0,'left')+np.searchsorted(ref,a0,'right'))/2
            prob=np.clip(r/len(ref),.5/len(ref),1-.5/len(ref));g[active,j]=ndtri(prob)
            for a,b in zip(d['off'][:-1],d['off'][1:]):
                ix=np.flatnonzero(active[a:b])+a
                if len(ix):
                    s=raw[ix,j];sd=s.std()
                    if sd>1e-12:x[ix,j]=(s-s.mean())/sd
            norm[str(d['names'][j])]=dict(active=int(active.sum()),inactive=int((~active).sum()),
                raw_unique=len(np.unique(ref)),gauss_unique=len(np.unique(g[active,j])),
                lower_clipped=int((prob==.5/len(ref)).sum()),upper_clipped=int((prob==1-.5/len(ref)).sum()))
            assert np.array_equal(rankdata(a0),rankdata(g[active,j]))
        assert np.allclose(x,d['head1_input'],atol=1e-12,rtol=0)
        assert np.array_equal(g,d['head2_input'])
        contribution_errors={}
        for h,xx in [(1,x),(2,g)]:
            contrib=xx*d[f'weights{h}'];score=contrib.sum(1)+d[f'intercept{h}']
            assert np.array_equal(contrib,d[f'contrib{h}'])
            residual_score=float(np.max(np.abs(score-d[f'score{h}'])))
            assert residual_score<1e-9;contribution_errors[str(h)]=residual_score
        # Independently reproduce sorted-largest-gap and stable top-k flags.
        gap=np.zeros(len(raw),bool)
        for a,b in zip(d['off'][:-1],d['off'][1:]):
            s=d['score1'][a:b];n=len(s);v=(s-s.mean())/max(s.std(),1e-8)
            if n==1:k=1
            else:
                ss=np.sort(v)[::-1];cap=min(int(np.ceil(n/2)),n-1)
                k=int(np.argmax(ss[:cap]-ss[1:cap+1]))+1
            gap[a+np.argsort(-v,kind='stable')[:k]]=True
        assert np.array_equal(gap,d['flags_gap'])
        tau=parity['benchmarks'][bench]['tau_replayed']
        assert np.array_equal(gap&(d['score2']>tau),d['flags_final'])
        err=np.zeros(len(raw),bool);labelled=np.zeros(len(raw),bool);invalid=[]
        pred=[]
        for i,(u,a,b) in enumerate(zip(d['uids'],d['off'][:-1],d['off'][1:])):
            f=np.flatnonzero(d['flags_final'][a:b]);pred.append(int(f[0]) if len(f) else -1)
            if bench=='processbench':
                k=gold[u]['label'];assert k==d['lab'][i] and b-a==gold[u]['n_steps']
                if k<0:labelled[a:b]=True
                else:labelled[a:a+k+1]=True;err[a+k]=True
            else:
                r=plabel[u];assert b-a==r['n_steps']
                invalid.extend([(str(u),int(k)) for k in r['error_steps'] if not 1<=k<=b-a])
                # Reproduce the frozen mapping explicitly, without certifying bounds.
                err[a:b]=np.isin(np.arange(1,b-a+1),r['error_steps'])
                labelled[a:b]=r['classification']!='correct'
        assert np.array_equal(err,d['err'])
        if bench=='prmbench':assert np.array_equal(labelled,d['keep'])
        dom=d['sub'] if bench=='processbench' else np.array(['prmbench']*len(d['uids']))
        stepdom=np.repeat(dom,np.diff(d['off']));cohorts={}
        for domain in sorted(set(dom)):
            am=dom==domain;mm=(stepdom==domain)&labelled
            vv=dict(n_answers=int(am.sum()),n_steps=int((stepdom==domain).sum()),
                    labelled_steps=int(mm.sum()),positive_error_steps=int((mm&err).sum()),channels={},fused={})
            for j in [0,2,13]:
                name=str(d['names'][j]);vv['channels'][name]={}
                for rep,xx in [('raw',raw),('head1_input',x),('head2_input',g)]:
                    vals=[]
                    for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])):
                        if not am[i] or (bench=='prmbench' and not labelled[a]):continue
                        k=int(d['lab'][i])
                        if k>0:vals.append(float(np.mean((xx[a+k,j]>xx[a:a+k,j])+.5*(xx[a+k,j]==xx[a:a+k,j]))))
                    value=mean(vals);vv['channels'][name][rep]=dict(prefix_within_AUC=value,pooled_labelled_AUC=auc(err[mm],xx[mm,j]))
                    expected[(bench,str(domain),rep,'onset_auc',name)]=value
            for h in [1,2]:
                vals=[];hits=0;ne=0
                for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])):
                    if not am[i] or (bench=='prmbench' and not labelled[a]):continue
                    k=int(d['lab'][i]);s=d[f'score{h}'][a:b]
                    if k>=0:ne+=1;hits+=int(s.argmax()==k)
                    if k>0:vals.append(float(np.mean((s[k]>s[:k])+.5*(s[k]==s[:k]))))
                value=mean(vals);vv['fused'][str(h)]=dict(prefix_within_AUC=value,top1_hits=hits,n_error_answers=ne,
                    pooled_labelled_AUC=auc(err[mm],d[f'score{h}'][mm]))
                expected[(bench,str(domain),f'score{h}','onset_auc',f'score{h}')]=value
            if bench=='processbench':
                p=np.array(pred);lab=d['lab'];e=am&(lab>=0);c=am&(lab<0)
                eh=int((p[e]==lab[e]).sum());ch=int((p[c]==-1).sum());ea=eh/e.sum();ca=ch/c.sum()
                vv['frozen_decision']=dict(exact_hits=eh,n_error=int(e.sum()),clean_hits=ch,n_clean=int(c.sum()),F1=200*ea*ca/(ea+ca) if ea+ca else 0)
            else:
                f=d['flags_final'];tp=int((~err&~f&mm).sum());fp=int((err&~f&mm).sum());tn=int((err&f&mm).sum());fn=int((~err&f&mm).sum())
                metric=50*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))
                assert abs(metric-parity['benchmarks'][bench]['final_metric'])<1e-10
                vv['frozen_decision']=dict(valid_positive_confusion=dict(tp=tp,fp=fp,tn=tn,fn=fn),PRMScore=metric)
            cohorts[str(domain)]=vv
        out['benchmarks'][bench]=dict(n_answers=len(d['uids']),n_steps=len(raw),all_dev=True,
            source_raw_exact=True,entropy_and_surprisal_top10_maxdiff=residual,normalization_maxdiff=float(np.max(np.abs(x-d['head1_input']))),
            rankgauss_exact=True,normalization=norm,contribution_max_errors=contribution_errors,
            gap_and_frozen_threshold_flags_exact=True,annotation_indices_out_of_range=len(invalid),domains=cohorts)
    feature_csv=BASE/'features/feature_metrics.csv'
    if feature_csv.exists():
        hashes[str(feature_csv.relative_to(ROOT))]=sha(feature_csv)
        for r in csv.DictReader(feature_csv.open()):
            key=tuple(r[k] for k in ['bench','domain','representation','statistic','feature'])
            if key not in expected:continue
            e=expected[key];assert int(r['n'])==e['n'],(key,r['n'],e)
            if e['mean'] is not None:assert abs(float(r['mean'])-e['mean'])<1e-12,(key,r['mean'],e)
            out['feature_worker_comparisons'].append(dict(key=list(key),n=e['n'],mean=e['mean'],status='PASS'))
    out['feature_worker_status']='PASS selected channel/fused AUC rows' if out['feature_worker_comparisons'] else 'PENDING feature_metrics.csv'
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel
    out['source_sha256']=hashes
    with (HERE/'EXPORT_CHECK.json').open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['benchmarks','source_sha256','feature_worker_comparisons']},indent=2))
    print('matched_feature_rows',len(out['feature_worker_comparisons']))
    for bench,b in out['benchmarks'].items():
        print(bench,b['n_answers'],b['n_steps'],'contrib',b['contribution_max_errors'],{d:v['frozen_decision'] for d,v in b['domains'].items()})


if __name__=='__main__':main()

"""Frozen standalone dev feature diagnostics; writes only next to this script.

Usage: main checkout .venv/bin/python -B <this file> [--prepare-only]
No fitting, label-based orientation, threshold selection, or model inference.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse
import csv
import hashlib
import json
import os
import sys

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(variable, '4')
import numpy as np
from scipy.stats import rankdata
import scipy

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / 'replay'
DRAWS, SEED = 2000, 20261126
DIGITS = ('digit_alternative', 'digit_spread', 'digit_alternative_innovation')
REPS = ('raw', 'head1_input', 'head2_input', 'contrib1', 'contrib2')
OWN = 'Qwen2.5-Math-7B-Instruct'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.integer,np.bool_)): return value.item()
    if isinstance(value, (float,np.floating)): return float(value) if np.isfinite(value) else None
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n')


def save_csv(name, rows):
    if not rows: return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        writer.writerows([{k:clean(v) for k,v in row.items()} for row in rows])


def auc_cols(y, x):
    y=np.asarray(y,bool); x=np.asarray(x,float)
    if x.ndim==1: x=x[:,None]
    n1=int(y.sum());n0=len(y)-n1
    if not n1 or not n0: return np.full(x.shape[1],np.nan)
    r=rankdata(x,axis=0)
    return (r[y].sum(0)-n1*(n1+1)/2)/(n1*n0)


def means(x, axis=0):
    x=np.asarray(x,float);n=np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x,axis=axis),n,out=np.full(np.shape(n),np.nan,float),where=n>0)


def summaries(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not len(v): return dict(n=0,mean=None,sd=None,p05=None,p25=None,median=None,p75=None,p95=None)
    q=np.quantile(v,[.05,.25,.5,.75,.95])
    return dict(n=len(v),mean=float(v.mean()),sd=float(v.std()),
                **dict(zip(('p05','p25','median','p75','p95'),map(float,q))))


def load(bench):
    path=REPLAY/f'{bench}_dev.npz'
    if not path.exists(): raise FileNotFoundError(f'Export not yet released: {path}')
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    required={'names','uids','off','group','generator','lab','err','keep','act','raw',
        'head1_input','head2_input','contrib1','contrib2','intercept1','intercept2',
        'score1','score2','flags_gap','flags_final','weights1','weights2'}
    required.add('sub' if bench=='processbench' else 'classification')
    assert required<=set(d),f'{bench}: missing {required-set(d)}'
    names=d['names'].astype(str);n=len(d['uids']);s=len(d['raw'])
    assert n=={'processbench':1695,'prmbench':3499}[bench],(bench,'unexpected DEV population',n)
    if 'side' in d: assert set(d['side'].astype(str))=={'dev'}
    assert names.shape==(16,) and len(set(names))==16
    assert d['off'].shape==(n+1,) and d['off'][0]==0 and d['off'][-1]==s
    assert np.all(np.diff(d['off'])>0) and len(set(d['uids']))==n
    for key in ('raw','head1_input','head2_input','contrib1','contrib2'):
        assert d[key].shape==(s,16),(bench,key,d[key].shape)
        assert np.isfinite(d[key]).all(),(bench,key,'nonfinite')
    for key in ('err','keep','score1','score2','flags_gap','flags_final'):
        assert d[key].shape==(s,),(bench,key,d[key].shape)
    for key in ('group','generator','lab'):
        assert d[key].shape==(n,),(bench,key,d[key].shape)
    assert d['act'].shape==(s,3)
    assert all(x in names for x in DIGITS)
    checks={}
    for h in (1,2):
        assert d[f'weights{h}'].shape==(16,)
        assert d[f'intercept{h}'].size==1
        err=np.max(np.abs(d[f'head{h}_input']*d[f'weights{h}']-d[f'contrib{h}']))
        reconstruction=np.max(np.abs(d[f'contrib{h}'].sum(1)+float(d[f'intercept{h}'].item())-d[f'score{h}']))
        assert err<=1e-9 and reconstruction<=1e-9,(bench,h,err,reconstruction)
        checks[f'head{h}_input_times_weights_max_abs']=float(err)
        checks[f'head{h}_sum_contributions_plus_intercept_max_abs']=float(reconstruction)
    assert not (d['flags_final'].astype(bool)&~d['flags_gap'].astype(bool)).any()
    lens=np.diff(d['off']); eligible=np.ones(n,bool)
    if bench=='prmbench':
        eligible=d['classification'].astype(str)!='correct'
        assert np.array_equal(d['keep'].astype(bool),np.repeat(eligible,lens))
    else: assert d['keep'].all()
    for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])):
        marked=np.flatnonzero(d['err'][a:b]&d['keep'][a:b])
        expected=int(marked[0]) if len(marked) else -1
        if eligible[i]: assert expected==d['lab'][i],(bench,str(d['uids'][i]),expected,d['lab'][i])
        if bench=='processbench': assert len(marked)<=1
    d.update(bench=bench,n=n,s=s,names=names,lens=lens,eligible=eligible)
    d['active']=np.ones((s,16),bool)
    for j,name in enumerate(DIGITS): d['active'][:,int(np.flatnonzero(names==name)[0])]=d['act'][:,j]
    d['domain']=d['sub'].astype(str) if bench=='processbench' else np.repeat('prmbench',n)
    d['group']=d['group'].astype(str)
    d['generator']=d['generator'].astype(str)
    d['onset_pos']=np.divide(d['lab'],np.maximum(lens-1,1))
    d['length_bin']=np.digitize(lens,[4,8,12,20],right=True)
    d['position_bin']=np.digitize(d['onset_pos'],[.25,.5,.75],right=True)
    d['stratum']=d['length_bin']*4+d['position_bin']
    contract=dict(bench=bench,path=str(path),sha256=sha(path),bytes=path.stat().st_size,
        n_answers=n,n_steps=s,n_scored_answers=int(eligible.sum()),
        n_scored_steps=int(d['keep'].sum()),n_controls_excluded=int((~eligible).sum()),
        names=names,checks=checks,weights1=d['weights1'],weights2=d['weights2'],
        n_by_domain=Counter(d['domain'][eligible]),generator_counts=Counter(d['generator'][eligible]),
        schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in d.items() if isinstance(v,np.ndarray)})
    return d,contract


def per_answer(d):
    n,p=d['n'],16
    matrices={rep:{} for rep in REPS}
    score_metrics={}
    competition=[];activity=[];distribution=[];invariance=[]
    for rep in REPS:
        for stat in ('onset_auc','onset_auc_active','full_first_top1','all_error_within_auc',
                     'onset_level','pre_correct_level','onset_minus_pre_correct','clean_mean','clean_max'):
            matrices[rep][stat]=np.full((n,p),np.nan)
    for h in (1,2):
        score_metrics[f'score{h}']={k:np.full((n,1),np.nan) for k in
            ('onset_auc','full_first_top1','onset_minus_pre_correct','pre_peak_beats_onset','later_peak_beats_onset')}
    for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])):
        if not d['eligible'][i]: continue
        y=d['err'][a:b].astype(bool);first=int(d['lab'][i]);active=d['active'][a:b]
        for rep in REPS:
            v=d[rep][a:b];m=matrices[rep]
            if first>=0:
                m['onset_level'][i]=v[first]
                m['full_first_top1'][i]=(v.argmax(0)==first).astype(float)
                if first>0:
                    m['onset_auc'][i]=((v[first]>v[:first])+.5*(v[first]==v[:first])).mean(0)
                    m['pre_correct_level'][i]=v[:first].mean(0)
                    m['onset_minus_pre_correct'][i]=v[first]-v[:first].mean(0)
                    for j in range(p):
                        pre=active[:first,j]
                        if active[first,j] and pre.any():
                            m['onset_auc_active'][i,j]=np.mean((v[first,j]>v[:first,j][pre])+.5*(v[first,j]==v[:first,j][pre]))
            else:
                m['clean_mean'][i]=v.mean(0);m['clean_max'][i]=v.max(0)
            if d['bench']=='prmbench': m['all_error_within_auc'][i]=auc_cols(y,v)
        if first>=0:
            for h in (1,2):
                v=d[f'score{h}'][a:b];c=d[f'contrib{h}'][a:b];m=score_metrics[f'score{h}']
                m['full_first_top1'][i,0]=int(v.argmax()==first)
                if first>0:
                    m['onset_auc'][i,0]=np.mean((v[first]>v[:first])+.5*(v[first]==v[:first]))
                    m['onset_minus_pre_correct'][i,0]=v[first]-v[:first].mean()
                pre=int(v[:first].argmax()) if first>0 else -1
                later=first+1+int(v[first+1:].argmax()) if first+1<len(v) else -1
                for side,k in (('pre',pre),('later',later)):
                    if k<0: continue
                    margin=v[first]-v[k];delta=c[first]-c[k]
                    assert abs(delta.sum()-margin)<2e-9
                    m['pre_peak_beats_onset' if side=='pre' else 'later_peak_beats_onset'][i,0]=int(margin<=0 if side=='pre' else margin<0)
                    for j,name in enumerate(d['names']):
                        competition.append(dict(bench=d['bench'],uid=str(d['uids'][i]),group=d['group'][i],
                            domain=d['domain'][i],generator=d['generator'][i],head=h,side=side,
                            n_steps=len(v),first_error=first,competitor_step=k,
                            competitor_label=('unlabelled' if d['bench']=='processbench' and k>first else 'error' if y[k] else 'correct'),
                            score_margin=margin,feature=name,onset_contribution=c[first,j],
                            competitor_contribution=c[k,j],contribution_margin=delta[j]))
        for j,name in enumerate(d['names']):
            activity.append(dict(bench=d['bench'],uid=str(d['uids'][i]),domain=d['domain'][i],feature=name,
                n_steps=b-a,n_active=int(active[:,j].sum()),n_inactive=int((~active[:,j]).sum()),
                raw_inactive_nonzero=int((d['raw'][a:b,j][~active[:,j]]!=0).sum()),
                input1_inactive_nonzero=int((d['head1_input'][a:b,j][~active[:,j]]!=0).sum()),
                input2_inactive_nonzero=int((d['head2_input'][a:b,j][~active[:,j]]!=0).sum())))
    # Distributions distinguish unlabelled PB tail from genuinely labelled correct steps.
    for domain in sorted(set(d['domain']))+(['ALL'] if len(set(d['domain']))>1 else []):
        amask=d['eligible']&((d['domain']==domain) if domain!='ALL' else True)
        regions={k:np.zeros(d['s'],bool) for k in ('onset','pre_correct','later_error','later_correct','later_unlabelled','clean_answer_steps')}
        for i in np.flatnonzero(amask):
            a,b=d['off'][i:i+2];f=int(d['lab'][i])
            if f<0: regions['clean_answer_steps'][a:b]=True;continue
            regions['onset'][a+f]=True;regions['pre_correct'][a:a+f]=True
            if d['bench']=='processbench':regions['later_unlabelled'][a+f+1:b]=True
            else:
                regions['later_error'][a+f+1:b]=d['err'][a+f+1:b]
                regions['later_correct'][a+f+1:b]=~d['err'][a+f+1:b]
        for rep in REPS:
            for j,name in enumerate(d['names']):
                for region,mask in regions.items():
                    if not mask.any():continue
                    for scope,keep in [('deployed',mask),('active_only',mask&d['active'][:,j])]:
                        distribution.append(dict(bench=d['bench'],domain=domain,representation=rep,feature=name,
                            region=region,activity=scope,**summaries(d[rep][keep,j])))
                for stat in ('onset_level','pre_correct_level','onset_minus_pre_correct','clean_mean','clean_max'):
                    distribution.append(dict(bench=d['bench'],domain=domain,representation=rep,feature=name,
                        region='answer_'+stat,activity='deployed',**summaries(matrices[rep][stat][amask,j])))
    for domain in sorted(set(d['domain'])):
        amask=d['eligible']&(d['domain']==domain)
        for j,name in enumerate(d['names']):
            raw=matrices['raw']['onset_auc'][amask,j]
            for rep in ('head1_input','head2_input'):
                other=matrices[rep]['onset_auc'][amask,j];valid=np.isfinite(raw)&np.isfinite(other)
                delta=other[valid]-raw[valid]
                invariance.append(dict(bench=d['bench'],domain=domain,feature=name,representation=rep,
                    is_digit=name in DIGITS,n_defined=int(valid.sum()),
                    n_auc_changed=int((np.abs(delta)>1e-12).sum()),max_abs_auc_change=float(np.max(np.abs(delta))) if len(delta) else None,
                    mean_auc_change=float(delta.mean()) if len(delta) else None))
    return matrices,score_metrics,competition,activity,distribution,invariance


class Bootstrap:
    def __init__(self,d):
        _,self.g=np.unique(d['group'],return_inverse=True)
        self.ng=int(self.g.max())+1
        self.w=np.random.default_rng(SEED).multinomial(self.ng,np.repeat(1/self.ng,self.ng),size=DRAWS).astype(float)

    def estimate(self,x,mask):
        if x.ndim==1:x=x[:,None]
        valid=np.isfinite(x)&mask[:,None]
        sums=np.zeros((self.ng,x.shape[1]));counts=np.zeros_like(sums)
        np.add.at(sums,self.g,np.where(valid,x,0));np.add.at(counts,self.g,valid.astype(float))
        live=np.any(counts>0,axis=1)
        numer=self.w[:,live]@sums[live];denom=self.w[:,live]@counts[live]
        draws=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
        n=valid.sum(0);ng=(counts>0).sum(0)
        return means(np.where(valid,x,np.nan)),draws,n,ng


def interval(draws):
    v=draws[np.isfinite(draws)]
    return [float(x) for x in np.quantile(v,[.025,.975])] if len(v)>=DRAWS*.9 else [None,None]


def contrast_rows(d,bs,x,names,rep,stat,left,right,label):
    rows=[]
    pa,ba,na,ga=bs.estimate(x,left);pb,bb,nb,gb=bs.estimate(x,right)
    for j,name in enumerate(names):
        reliable=min(na[j],nb[j],ga[j],gb[j])>=10
        ndraw=int(np.isfinite(ba[:,j]-bb[:,j]).sum())
        lo,hi=interval(ba[:,j]-bb[:,j]) if reliable else (None,None)
        rows.append(dict(bench=d['bench'],contrast=label,representation=rep,statistic=stat,feature=name,
            adjustment='unadjusted',left_mean=pa[j],right_mean=pb[j],difference=pa[j]-pb[j],
            ci95_low=lo,ci95_high=hi,n_left=int(na[j]),n_right=int(nb[j]),
            groups_left=int(ga[j]),groups_right=int(gb[j]),valid_bootstrap_draws=ndraw,
            status='ok' if reliable and lo is not None else 'insufficient'))
    # Fixed common-support standardization; a stratum must have >=3 usable answers per side.
    strata=[]
    for cell in sorted(set(d['stratum'][left])&set(d['stratum'][right])):
        aa=left&(d['stratum']==cell);bbm=right&(d['stratum']==cell)
        va,da,nla,_,=bs.estimate(x,aa);vb,db,nrb,_=bs.estimate(x,bbm)
        support=(nla>=3)&(nrb>=3)
        if support.any():strata.append((aa,bbm,va-vb,da-db,nla,nrb,support))
    for j,name in enumerate(names):
        support=[row for row in strata if row[-1][j]]
        if not support:continue
        total=sum(int(row[4][j]+row[5][j]) for row in support)
        point=0.;boot=np.zeros(DRAWS);nl=nr=0;sel_l=np.zeros(d['n'],bool);sel_r=sel_l.copy()
        for aa,bbm,v,draw,nla,nrb,_ in support:
            weight=(nla[j]+nrb[j])/total
            point+=weight*v[j];boot+=weight*draw[:,j]
            nl+=int(nla[j]);nr+=int(nrb[j]);sel_l|=aa&np.isfinite(x[:,j]);sel_r|=bbm&np.isfinite(x[:,j])
        ngl=len(np.unique(d['group'][sel_l]));ngr=len(np.unique(d['group'][sel_r]))
        reliable=min(nl,nr,ngl,ngr)>=10
        lo,hi=interval(boot) if reliable else (None,None)
        rows.append(dict(bench=d['bench'],contrast=label,representation=rep,statistic=stat,feature=name,
            adjustment='common_length_position_strata',difference=point,ci95_low=lo,ci95_high=hi,
            n_left=nl,n_right=nr,groups_left=ngl,groups_right=ngr,n_strata=len(support),
            valid_bootstrap_draws=int(np.isfinite(boot).sum()),
            status='ok' if reliable and lo is not None else 'insufficient_bootstrap_support'))
    return rows


def analyze(d):
    matrices,scores,competition,activity,distribution,invariance=per_answer(d)
    feature_rows=[];contrasts=[];domain_summary=[];bs=Bootstrap(d)
    domains=sorted(set(d['domain']))
    for domain in domains+(['ALL'] if len(domains)>1 else []):
        mask=d['eligible']&((d['domain']==domain) if domain!='ALL' else True)
        eligible_first=mask&(d['lab']>0)
        domain_summary.append(dict(bench=d['bench'],domain=domain,n_answers=int(mask.sum()),
            n_groups=len(np.unique(d['group'][mask])),n_errors=int((mask&(d['lab']>=0)).sum()),
            n_clean=int((mask&(d['lab']<0)).sum()),n_onset_defined=int(eligible_first.sum()),
            length=summaries(d['lens'][mask]),onset_relative_position=summaries(d['onset_pos'][eligible_first])))
        for rep,stats in list(matrices.items())+list(scores.items()):
            names=d['names'] if rep in REPS else [rep]
            for stat,x in stats.items():
                point=means(np.where(mask[:,None],x,np.nan));n=np.isfinite(x[mask]).sum(0)
                for j,name in enumerate(names):
                    feature_rows.append(dict(bench=d['bench'],domain=domain,representation=rep,statistic=stat,
                        feature=name,n=int(n[j]),mean=point[j],status='ok' if n[j]>=10 else 'insufficient'))
        if d['bench']=='prmbench':
            step_mask=d['keep'].astype(bool)
            for rep in REPS:
                for j,name in enumerate(d['names']):
                    y=d['err'][step_mask].astype(bool);v=d[rep][step_mask,j]
                    # Reporting every step is descriptive; >=10 answers containing each class.
                    npos=sum(d['err'][a:b].any() for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])) if mask[i])
                    nneg=sum((~d['err'][a:b]).any() for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])) if mask[i])
                    feature_rows.append(dict(bench=d['bench'],domain=domain,representation=rep,statistic='all_error_pooled_auc',
                        feature=name,n=len(y),mean=auc_cols(y,v)[0] if min(npos,nneg)>=10 else None,
                        status='ok' if min(npos,nneg)>=10 else 'insufficient'))
    pairs=[]
    if d['bench']=='processbench':
        for a,b in combinations(domains,2):pairs.append((d['domain']==a,d['domain']==b,f'{a} minus {b}'))
        for domain in domains:
            if 'omni' in domain.lower() or 'olympiad' in domain.lower():
                valid=d['generator']!=''
                own=(d['domain']==domain)&(d['generator']==OWN)
                other=(d['domain']==domain)&(d['generator']!=OWN)&valid
                pairs.append((own,other,f'{domain}: own_generator minus other_generators'))
    # Primary raw/input/contribution AUCs; absolute level and onset contrast reveal shifts.
    for left,right,label in pairs:
        left&=d['eligible'];right&=d['eligible']
        for rep,stats in list(matrices.items())+list(scores.items()):
            names=d['names'] if rep in REPS else [rep]
            stats_to_use=('onset_auc','onset_auc_active') if rep in REPS else ('onset_auc','full_first_top1','pre_peak_beats_onset','later_peak_beats_onset')
            for stat in stats_to_use:
                contrasts.extend(contrast_rows(d,bs,stats[stat],names,rep,stat,left,right,label))
            if rep in ('raw','head2_input','contrib1','contrib2'):
                for stat in ('onset_level','onset_minus_pre_correct','clean_mean'):
                    contrasts.extend(contrast_rows(d,bs,stats[stat],names,rep,stat,left,right,label))
    return dict(feature_rows=feature_rows,contrasts=contrasts,competition=competition,
                activity=activity,distributions=distribution,invariance=invariance,
                domains=domain_summary,matrices=matrices,scores=scores)


def plot_heatmaps(all_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for bench,d,out in all_data:
        domains=sorted(set(d['domain']));names=d['names'];rows=[];labels=[]
        for domain in domains:
            mask=d['eligible']&(d['domain']==domain)
            for rep in ('raw','head1_input','head2_input'):
                rows.append(means(out['matrices'][rep]['onset_auc'][mask]));labels.append(f'{domain}: {rep}')
        matrix=np.array(rows)
        fig,ax=plt.subplots(figsize=(15,max(3,len(rows)*.46)))
        im=ax.imshow(np.ma.masked_invalid(matrix),cmap='RdYlGn',vmin=.35,vmax=.9,aspect='auto')
        ax.set_xticks(range(16),names,rotation=48,ha='right',fontsize=9)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        for i in range(len(labels)):
            for j in range(16):
                if np.isfinite(matrix[i,j]):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',fontsize=8)
        ax.set_title(f'{bench}: does each channel rank the first error above earlier correct steps?\nAnswer-mean AUC; frozen orientation; dev only',fontsize=12)
        fig.colorbar(im,ax=ax,label='Within-answer AUC',shrink=.8)
        fig.tight_layout();fig.savefig(HERE/f'{bench}_feature_onset_auc.png',dpi=170);plt.close(fig)
        # Contributions can reverse or erase channel ordering through frozen weights.
        rows=[];labels=[]
        for domain in domains:
            mask=d['eligible']&(d['domain']==domain)
            for rep in ('head1_input','contrib1','head2_input','contrib2'):
                rows.append(means(out['matrices'][rep]['onset_auc'][mask]));labels.append(f'{domain}: {rep}')
        matrix=np.array(rows)
        fig,ax=plt.subplots(figsize=(15,max(3,len(rows)*.43)))
        im=ax.imshow(np.ma.masked_invalid(matrix),cmap='RdBu',vmin=0,vmax=1,aspect='auto')
        ax.set_xticks(range(16),names,rotation=48,ha='right',fontsize=9);ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_title(f'{bench}: frozen weights can preserve, reverse, or erase channel ranking\nInput versus weighted contribution AUC; no refit',fontsize=12)
        fig.colorbar(im,ax=ax,label='Within-answer AUC',shrink=.8)
        fig.tight_layout();fig.savefig(HERE/f'{bench}_weighting_auc.png',dpi=170);plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:
        print('Analysis code prepared; no exports opened.');return
    data=[];contracts=[]
    try:
        for bench in ('processbench','prmbench'):
            d,c=load(bench);data.append((bench,d));contracts.append(c)
    except Exception as exc:
        write_json(HERE/'INPUT_CONTRACT.json',dict(status='FAIL',error=repr(exc),loaded=contracts))
        raise
    assert np.array_equal(data[0][1]['names'],data[1][1]['names'])
    write_json(HERE/'INPUT_CONTRACT.json',dict(status='PASS',inputs=contracts))
    output=[]
    for bench,d in data:
        print('Analyzing',bench,d['n'],d['s'],flush=True)
        out=analyze(d);output.append((bench,d,out))
        print('Completed',bench,'contrasts',len(out['contrasts']),flush=True)
    for key,filename in [('feature_rows','feature_metrics.csv'),('contrasts','contrasts.csv'),
        ('competition','competition.csv'),('activity','activity.csv'),('distributions','distributions.csv'),('invariance','normalization_invariance.csv')]:
        save_csv(filename,[row for _,_,out in output for row in out[key]])
    plot_heatmaps(output)
    manifest=dict(scope=json.loads((HERE/'PLAN.json').read_text()),
        environment=dict(python=sys.executable,version=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        analysis_sha256=sha(Path(__file__)),input_contract=contracts,
        domains=[row for _,_,out in output for row in out['domains']],
        normalization_invariance=[row for _,_,out in output for row in out['invariance']],
        outputs={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(HERE.iterdir()) if p.suffix in ('.csv','.png')},
        limitations=['Exploratory label-using dev diagnostics; pointwise bootstrap intervals across many contrasts.',
            'No new fitted adjustment: fixed common-support length/position strata can leave residual confounding.',
            'PB tails are unlabelled, not correct; PRMB controls excluded.',
            'Raw levels across channels have different units; compare changes within each channel.',
            'Negative contribution weights reverse AUC by design, zero weights yield ties. No labels used to orient.'])
    write_json(HERE/'RESULT.json',manifest)
    print('DONE',HERE/'RESULT.json',flush=True)


if __name__=='__main__':main()

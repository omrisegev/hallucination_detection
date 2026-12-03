"""Synthetic-only readout/threshold selection. Never opens real correctness fields."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import hashlib,importlib.util,json,sys,time
import numpy as np
from scipy.stats import rankdata

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
REPLAY=ROOT/'results/ssl_feature_diagnostics_v1_2026-11-26/replay'
SNAP=REPLAY/'snapshot';OLD=ROOT/'results/ssl_drop_energy_js_dev_v1_2026-11-26'
os.environ['HD_ROOT']=str(SNAP);sys.path.insert(0,str(SNAP/'results/ssl_one_experiment_v1'))
import ssl_lib as L
import ssl_data as D
import run_analysis as RA
spec=importlib.util.spec_from_file_location('existing_ablation',OLD/'run.py');A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
assert A.L is L and Path(L.FU.__file__).resolve()==SNAP/'spectral_utils/fusion_utils.py'
READOUTS=('top10','top3','top5','top20','top40','top10_drop1','mean','median','p90')
FEATURE_KEYS=('names','uids','off','group','sub','act','raw','head1_input','head2_input',
              'score1','score2','weights1','weights2','flags_gap','flags_final')
FOLDS=('fit','validation','calibration','evaluation');SEED=20261127

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,(np.integer,np.bool_)):return x.item()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else ('-Infinity' if x<0 else 'Infinity')
    return x
def save(path,x):path.write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n')
def features(bench):
    with np.load(REPLAY/f'{bench}_dev.npz',allow_pickle=False) as z:return {k:z[k] for k in FEATURE_KEYS}

def partition(z,bench):
    strata={}
    for g in np.unique(z['group']):
        st='+'.join(sorted(set(z['sub'][z['group']==g]))) if bench=='processbench' else 'all'
        strata.setdefault(st,[]).append(str(g))
    mapping={}
    for st,groups in strata.items():
        groups.sort(key=lambda g:hashlib.sha256(f'{SEED}|{bench}|{g}'.encode()).hexdigest())
        n=len(groups);cuts=[0,int(.4*n),int(.6*n),int(.8*n),n]
        for i,f in enumerate(FOLDS):
            for g in groups[cuts[i]:cuts[i+1]]:mapping[g]=f
    assert len(mapping)==len(np.unique(z['group']))
    return np.array([mapping[str(g)] for g in z['group']]),mapping

def pool_original(bench,z):
    f=A.load_npz(REPLAY/'dev_inputs/steps'/f'STEPS_{bench}_C.npz')
    assert np.array_equal(f['uids'],z['uids']) and np.array_equal(f['offsets'],z['off'])
    p=D.Pool();p.bench=bench;p.V='C';p.uids=f['uids'];p.parent=p.uids.copy();p.off=f['offsets']
    p.group=z['group'];p.side=np.full(len(p.uids),'dev')
    p.top=f['top'];p.hard=f['stats'].astype(float);p.step5=f['step5'].astype(float)
    p.act=f['digit_active'];p.nonempty=f['nonempty'];p.ntok=f['ntok']
    assert np.array_equal(D.readout(p),z['raw'])
    return p

def prefixes(items,bench):
    p=D.Pool();p.bench=bench;p.V='PREFIX'
    for k in ('top','hard','step5','act','nonempty','ntok'):
        setattr(p,k,np.concatenate([getattr(q,k)[q.off[j]:q.off[j]+e+1] for q,j,e in items]))
    p.off=np.r_[0,np.cumsum([e+1 for _,_,e in items])].astype(int)
    return p

def pair_pools(bench,c,z):
    split=json.loads((REPLAY/'dev_inputs/inputs/SPLIT.json').read_text())
    ci=[];wi=[];ks=[];parents=[];families=[];relative=[]
    for family in ('V3','V4'):
        v=D.load_pool(OLD/'inputs',bench,family,split);assert set(v.side)=={'dev'}
        v,dropped=RA.aligned(v,c);assert dropped==0
        pj=RA.parent_index(v,c)
        for j in range(v.n):
            k=int(v.k[j])
            if k<1:continue
            ci.append((c,pj[j],k));wi.append((v,j,k));ks.append(k);parents.append(str(v.parent[j]));families.append(family)
            relative.append(k/max(c.off[pj[j]+1]-c.off[pj[j]]-1,1))
    pc,pw=prefixes(ci,bench),prefixes(wi,bench)
    n=len(ks);off=np.r_[0,np.cumsum(np.tile(np.array(ks)+1,2))].astype(int)
    known=A.load_npz(OLD/f'{bench}_SYNTHETIC.npz')
    assert np.array_equal(np.diff(off),np.diff(known['off']))
    assert np.array_equal(parents,known['parent'][:n])
    assert np.array_equal(families,known['family'][:n])
    pos={str(u):i for i,u in enumerate(z['uids'])}
    parent_indices=np.array([pos[p] for p in parents]);groups=z['group'][parent_indices]
    nc=pc.ntok[pc.off[1:]-1];nw=pw.ntok[pw.off[1:]-1]
    ratio=nw/np.maximum(nc,1)
    eligible=(nc>0)&(nw>0)&(ratio>=.8)&(ratio<=1.25)
    meta=dict(n_pairs=n,off=off,kerr=np.r_[np.full(n,-1),ks],parent=np.tile(parents,2),
        sub=np.array([p.rsplit('-',1)[0] for p in np.tile(parents,2)]),
        family=np.array(families),group=groups,parent_indices=parent_indices,
        eligible=eligible,clean_ntok=nc,wrong_ntok=nw,token_length_ratio=ratio,
        original_relative_position=np.array(relative))
    return pc,pw,meta,known

def readout(p,name,prefix=False):
    raw=D.readout(p)
    if name!='top10':
        if name in ('mean','median','p90'):
            tok=p.hard[:,:,{'mean':1,'median':2,'p90':3}[name]].copy()
        else:
            n=10 if name=='top10_drop1' else int(name[3:])
            values=p.top[:,:,:n].astype(float)
            if name=='top10_drop1':
                v=values[:,:,1:];ok=np.isfinite(v);num=np.where(ok,v,0).sum(2);den=ok.sum(2)
                tok=np.divide(num,den,out=values[:,:,0].copy(),where=den>0)
            else:
                ok=np.isfinite(values);num=np.where(ok,values,0).sum(2);den=ok.sum(2)
                tok=np.divide(num,den,out=np.zeros_like(num),where=den>0)
        if p.bench=='prmbench' and not p.nonempty.all():
            tok[~p.nonempty]=np.nan;tok=L.fill_empty_answer_mean(tok,p.off,p.nonempty)
        raw[:,:11]=tok
    if prefix:
        for a,b in zip(p.off[:-1],p.off[1:]):
            v=raw[a:b,11];m=np.isfinite(v)
            if m.any():
                mu,sd=v[m].mean(),v[m].std();raw[a:b,11]=np.where(m,(v-mu)/sd if sd>1e-12 else 0,v)
    assert np.isfinite(raw).all()
    return raw

def family_weights(groups):
    _,inv,n=np.unique(groups,return_inverse=True,return_counts=True)
    w=1/n[inv];return w/w.sum()

def response(real,ps,p,mask,polarity=None):
    out={};n=p['n_pairs'];ends=p['off'][1:]-1
    for h in (0,1):
        sd=float(real[h].std());sd=max(sd,1e-12)
        delta=(ps[h][ends[n:]]-ps[h][ends[:n]])/sd
        for family in ('V3','V4'):
            m=mask&(p['family']==family);assert m.sum()>=1
            w=family_weights(p['group'][m]);d=delta[m]
            basewin=float(w@((d>0)+.5*(d==0)))
            key=f'head{h+1}_{family}'
            sign=(1. if basewin>=.5 else -1.) if polarity is None else polarity[key]['polarity']
            dd=sign*d
            out[key]=dict(n=int(m.sum()),polarity=sign,win=float(w@((dd>0)+.5*(dd==0))),effect=float(w@dd))
    return out

def preserves(now,base):
    checks={}
    for k,b in base.items():
        n=now[k];limit=.8*b['effect'] if b['effect']>0 else b['effect']-.02
        checks[k]=dict(pass_=bool(n['win']>=b['win']-.02-1e-12 and n['effect']>=limit-1e-12),
                       win_margin=float(n['win']-b['win']),effect_margin=float(n['effect']-limit))
    return all(c['pass_'] for c in checks.values()),checks

def nuisance_projection(z,c,fold,side):
    n=np.diff(c.off);ans=np.repeat(np.arange(len(n)),n);m=fold[ans]==side
    rel=(np.arange(len(ans))-c.off[:-1][ans])/np.maximum(n[ans]-1,1)
    length=np.log1p(c.ntok);design=np.c_[np.ones(len(ans)),rel,rel**2,length,length**2,rel*length]
    _,gidx,ng=np.unique(z['group'],return_inverse=True,return_counts=True)
    w=1/(ng[gidx[ans]]*n[ans]);w=w[m];w/=w.sum()
    return m,design[m],w

def nuisance(column,projection):
    m,d,w=projection;y=rankdata(column[m]);y=y-np.average(y,weights=w)
    sw=np.sqrt(w);beta=np.linalg.lstsq(d*sw[:,None],y*sw,rcond=None)[0]
    denom=float(w@(y*y))
    return 0. if denom<=1e-20 else float(np.clip(1-(w@((y-d@beta)**2))/denom,0,1))

def slice_pairs(p,ids):
    n=p['n_pairs'];ans=np.r_[ids,ids+n]
    rows=np.concatenate([np.arange(p['off'][j],p['off'][j+1]) for j in ans])
    q=dict(n_pairs=len(ids),off=np.r_[0,np.cumsum(np.diff(p['off'])[ans])].astype(int),
           kerr=p['kerr'][ans],sub=p['sub'][ans])
    return q,rows

def fit_maps(x1,x2,fusion):
    if fusion=='lsml':
        s1,w1,m1=L.lsml_linear(x1);s2,w2,m2=L.lsml_linear(x2)
    else:
        w1=np.ones(16)/16;w2=w1.copy();s1=x1.mean(1);s2=x2.mean(1);m1=m2=dict(method='arithmetic mean')
    sign=1. if np.corrcoef(s1,s2)[0,1]>=0 else -1.;s2*=sign;w2*=sign
    return [s1,s2],[w1,w2],[m1,m2]

def main():
    start=time.monotonic();source_paths=[Path(__file__),HERE/'PROTOCOL.md',OLD/'run.py',
         SNAP/'spectral_utils/fusion_utils.py',SNAP/'results/ssl_one_experiment_v1/ssl_lib.py',
         ROOT/'spectral_utils/fusion_utils.py']
    for b in ('processbench','prmbench'):
        source_paths += [REPLAY/f'{b}_dev.npz',REPLAY/'dev_inputs/steps'/f'STEPS_{b}_C.npz',
                         OLD/f'{b}_SYNTHETIC.npz']
        for v in ('V3','V4'):
            source_paths += [OLD/'inputs/steps'/f'STEPS_{b}_{v}.npz',OLD/'inputs/inputs'/f'SIDECAR_{b}_{v}.jsonl']
    hashes={str(p):sha(p) for p in source_paths}
    save(HERE/'PHASE1_MANIFEST.json',dict(sources=hashes,readouts=READOUTS,seed=SEED,
        no_real_correctness_fields_read=True,step_channels_fixed=True,python=sys.executable))
    results={}
    for bench in ('processbench','prmbench'):
        print('Preparing feature-only bank',bench,flush=True)
        z=features(bench);fold,mapping=partition(z,bench);c=pool_original(bench,z)
        pc,pw,p,known=pair_pools(bench,c,z)
        p['fold']=fold[p['parent_indices']]
        masks={f:p['eligible']&(p['fold']==f) for f in FOLDS}
        availability={f:{v:int((m&(p['family']==v)).sum()) for v in ('V3','V4')} for f,m in masks.items()}
        assert all(availability[f][v]>=20 for f in ('fit','validation') for v in ('V3','V4')),availability
        assert masks['calibration'].sum()>0 and (fold=='evaluation').sum()>0
        if bench=='processbench':
            for f in ('validation','calibration'):
                for sub in L.SUBSETS:
                    assert int((masks[f]&(p['sub'][:p['n_pairs']]==sub)).sum())>=10,(f,sub,'insufficient pseudo domain coverage')
        assert not set(p['group'][masks['evaluation']])&set(p['group'][masks['fit']|masks['validation']|masks['calibration']])
        print(bench,'eligible pairs',availability,flush=True)
        pp_act=np.r_[pc.act,pw.act]
        reals=[];prefix=[];raws=[];X1=[];X2=[]
        for name in READOUTS:
            raw=readout(c,name);rawp=np.r_[readout(pc,name,True),readout(pw,name,True)]
            if name=='top10':
                assert np.array_equal(raw,z['raw']);assert np.allclose(rawp,known['raw'],atol=1e-12,rtol=0)
            x1=L.r0_cols(raw,c.act,c.off);px1=L.r0_cols(rawp,pp_act,p['off'])
            rg=L.RankGauss(raw,c.act);x2=rg(raw,c.act);px2=rg(rawp,pp_act)
            if name=='top10':
                assert np.array_equal(x1,z['head1_input']) and np.array_equal(x2,z['head2_input'])
            raws.append(raw);X1.append(x1);X2.append(x2);reals.append([x1,x2]);prefix.append([px1,px2])
            print(bench,'prepared',name,flush=True)
        proj={f:nuisance_projection(z,c,fold,f) for f in ('fit','validation')}
        selection=[];choices=np.zeros(16,int)
        for j in range(11):
            r0=[a[:,j] for a in reals[0]];p0=[a[:,j] for a in prefix[0]]
            bf=response(r0,p0,p,masks['fit']);bv=response(r0,p0,p,masks['validation'],bf)
            baselineJ={f:float(np.mean([nuisance(a[:,j],proj[f]) for a in reals[0]])) for f in proj}
            candidates=[]
            for i,name in enumerate(READOUTS):
                rr=[a[:,j] for a in reals[i]];ps=[a[:,j] for a in prefix[i]]
                rf=response(rr,ps,p,masks['fit'],bf);passed,checks=preserves(rf,bf)
                jj=float(np.mean([nuisance(a[:,j],proj['fit']) for a in reals[i]]))
                candidates.append(dict(index=i,readout=name,fit_J=jj,fit_response=rf,fit_guard=passed,fit_guard_details=checks))
            allowed=[r for r in candidates if r['fit_guard']]
            assert all(np.isfinite(r['fit_J']) for r in candidates)
            best_loss=min(r['fit_J'] for r in allowed)
            winner=next(r for r in allowed if r['fit_J']<=best_loss+1e-12)
            chosen=winner['index'];reason='fit_winner'
            if baselineJ['fit']<1e-8 or winner['fit_J']>baselineJ['fit']*.9:
                chosen=0;reason='no_10pct_fit_nuisance_gain'
            rr=[a[:,j] for a in reals[chosen]];ps=[a[:,j] for a in prefix[chosen]]
            rv=response(rr,ps,p,masks['validation'],bf);vp,vd=preserves(rv,bv)
            valJ=float(np.mean([nuisance(a[:,j],proj['validation']) for a in reals[chosen]]))
            if chosen and (not vp or valJ>baselineJ['validation']*.95):
                chosen=0;reason='validation_revert'
            choices[j]=chosen
            selection.append(dict(feature=str(z['names'][j]),baseline_J=baselineJ,baseline_fit_response=bf,
                baseline_validation_response=bv,candidates=candidates,fit_winner=winner['readout'],
                validation_J=valJ,validation_response=rv,validation_guard=vp,validation_guard_details=vd,
                selected=READOUTS[chosen],reason=reason))
        def mix(which):
            real=[np.column_stack([reals[which[j]][h][:,j] for j in range(16)]) for h in (0,1)]
            ps=[np.column_stack([prefix[which[j]][h][:,j] for j in range(16)]) for h in (0,1)]
            return real,ps
        baseline_real,baseline_prefix=mix(np.zeros(16,int));new_real,new_prefix=mix(choices)
        bs,bw,bmeta=fit_maps(*baseline_real,'lsml');ns,nw,nmeta=fit_maps(*new_real,'lsml')
        assert np.allclose(bw[0],z['weights1'],atol=1e-10,rtol=0) and np.allclose(bw[1],z['weights2'],atol=1e-10,rtol=0)
        assert np.allclose(bs[0],z['score1'],atol=1e-9,rtol=0) and np.allclose(bs[1],z['score2'],atol=1e-9,rtol=0)
        bp=[baseline_prefix[h]@bw[h] for h in (0,1)];npref=[new_prefix[h]@nw[h] for h in (0,1)]
        fit_base=response(bs,bp,p,masks['fit']);val_base=response(bs,bp,p,masks['validation'],fit_base)
        val_new=response(ns,npref,p,masks['validation'],fit_base);joint_ok,joint_details=preserves(val_new,val_base)
        valp,valrows=slice_pairs(p,np.flatnonzero(masks['validation']))
        val_base_cal=A.calibrate(bench,L.gap_flags(bp[0][valrows],valp['off']),bp[1][valrows],valp)
        val_new_cal=A.calibrate(bench,L.gap_flags(npref[0][valrows],valp['off']),npref[1][valrows],valp)
        metricguard=val_new_cal['synthetic_metric']>=val_base_cal['synthetic_metric']-1
        joint=dict(response_pass=joint_ok,response_details=joint_details,baseline_response=val_base,
                   selected_response=val_new,synthetic_metric_pass=metricguard,
                   baseline_synthetic_metric=val_base_cal['synthetic_metric'],selected_synthetic_metric=val_new_cal['synthetic_metric'])
        proposed=choices.copy()
        if not (joint_ok and metricguard):choices[:]=0;new_real,new_prefix=baseline_real,baseline_prefix
        # A global reversion is frozen here, before any real correctness is opened.
        arrays=dict(uids=z['uids'],off=z['off'],real_fold=fold,pair_parent=p['parent'],pair_off=p['off'],
              pair_kerr=p['kerr'],pair_family=p['family'],pair_group=p['group'],pair_fold=p['fold'],
              pair_eligible=p['eligible'],pair_ntok_clean=p['clean_ntok'],pair_ntok_wrong=p['wrong_ntok'],
              selected_indices=choices,proposed_indices=proposed,real_group=z['group'],pair_sub=p['sub'])
        plans={}
        calp,calrows=slice_pairs(p,np.flatnonzero(masks['calibration']))
        for bank,(rr,ps) in [('top10',(baseline_real,baseline_prefix)),('selected',(new_real,new_prefix))]:
            for fusion in ('lsml','equal'):
                name=bank+'_'+fusion;s,w,meta=fit_maps(*rr,fusion);pp=[ps[h]@w[h] for h in (0,1)]
                pgap=L.gap_flags(pp[0],p['off']);gap=L.gap_flags(s[0],z['off'])
                cal=A.calibrate(bench,pgap[calrows],pp[1][calrows],calp)
                flags=gap&(s[1]>cal['tau'])
                plans[name]=dict(calibration=cal,head1_fit=meta[0],head2_fit=meta[1],weights1=w[0],weights2=w[1])
                for k,v in dict(score1=s[0],score2=s[1],gap=gap,flags=flags,pseudo_score1=pp[0],pseudo_score2=pp[1],pseudo_gap=pgap).items():arrays[name+'_'+k]=v
        # Original all-pair threshold / flags are contextual only, not the matched calibration baseline.
        originalgap=L.gap_flags(z['score1'],z['off']);assert np.array_equal(originalgap,z['flags_gap'])
        assert np.array_equal(originalgap&(z['score2']>A.E.TAU[bench]),z['flags_final'])
        arrays['frozen_flags']=z['flags_final']
        np.savez_compressed(HERE/f'{bench}_PHASE1.npz',**arrays)
        chosenraw=np.column_stack([raws[choices[j]][:,j] for j in range(16)])
        np.savez_compressed(HERE/f'{bench}_SELECTED_INPUTS.npz',raw=chosenraw,head1_input=new_real[0],head2_input=new_real[1],
                            pseudo_head1_input=new_prefix[0],pseudo_head2_input=new_prefix[1])
        results[bench]=dict(n_real_answers=len(z['uids']),n_real_steps=len(z['raw']),n_pairs=p['n_pairs'],
                eligible_pair_counts=availability,real_fold_counts={f:int((fold==f).sum()) for f in FOLDS},
                eligible_pair_question_groups={f:{v:len(np.unique(p['group'][m&(p['family']==v)])) for v in ('V3','V4')} for f,m in masks.items()},
                group_fold_map=mapping,selection=selection,proposed={str(z['names'][j]):READOUTS[proposed[j]] for j in range(11)},
                selected={str(z['names'][j]):READOUTS[choices[j]] for j in range(11)},joint_guard=joint,
                global_revert=bool(not(joint_ok and metricguard)),plans=plans,
                parity='PASS: top10 matrices, twin ordering/values, original weights and flags',
                phase1_file_sha256=sha(HERE/f'{bench}_PHASE1.npz'))
        print(bench,'selected',results[bench]['selected'],'global_revert',results[bench]['global_revert'],flush=True)
    assert all(sha(p)==h for p,h in hashes.items()),'Protected source/input changed'
    save(HERE/'PHASE1_RESULT.json',dict(status='PASS',benchmarks=results,seconds=time.monotonic()-start,
             all_real_labels_unopened=True,protected_files_unchanged=True))
    save(HERE/'PHASE1_FREEZE.json',dict(files={str(p):sha(p) for p in [HERE/'PROTOCOL.md',HERE/'PHASE1_RESULT.json',
         *[HERE/f'{b}_PHASE1.npz' for b in results],*[HERE/f'{b}_SELECTED_INPUTS.npz' for b in results]]},
         command=f'{sys.executable} -B {Path(__file__)}',ready_for_real_dev_evaluation=True))
    print('PHASE1 FROZEN: ready to open real dev correctness labels',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        save(HERE/'PHASE1_FAIL_STOP.json',dict(type=type(e).__name__,message=str(e)))
        raise

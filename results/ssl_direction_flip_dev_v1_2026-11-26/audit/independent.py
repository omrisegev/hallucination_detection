"""Independent saved-arm audit. No fitting, variants or threshold calibration."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from scipy.special import ndtri

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[2]
REPLAY=ROOT/'results/ssl_feature_diagnostics_v1_2026-11-26/replay'
INPUT=REPLAY.parent/'inputs/metadata'
FROZEN=ROOT/'results/ssl_step_threshold_v1'
ARMS=['baseline','flip_fixed_weights','flip_refit_lsml']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def first(flags,off):
    pred=np.full(len(off)-1,-1,int)
    for i,(a,b) in enumerate(zip(off[:-1],off[1:])):
        ix=np.where(flags[a:b])[0]
        if len(ix):pred[i]=ix[0]
    return pred


def gap_rule(score,off):
    f=np.zeros(len(score),bool)
    for a,b in zip(off[:-1],off[1:]):
        x=score[a:b];n=b-a
        x=(x-x.mean())/max(x.std(),1e-8)
        order=np.argsort(-x,kind='stable');s=np.sort(x)[::-1]
        k=1 if n==1 else int(np.argmax(np.diff(-s)[:min((n+1)//2,n-1)]))+1
        f[a+order[:k]]=True
    return f


def official_prmb(counts):
    # Positive class here is VALID; counts order TP FP TN FN.
    tp,fp,tn,fn=np.asarray(counts,float).T
    return 50*(np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=(2*tp+fp+fn)>0)+
               np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tn),where=(2*tn+fp+fn)>0))


def main():
    report=json.loads((BASE/'RESULT.json').read_text())
    split=json.loads((INPUT/'SPLIT.json').read_text())
    gold_path=ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json'
    gold={r['uid']:r for r in json.loads(gold_path.read_text())}
    prgold={r['idx']:r for r in json.loads((INPUT/'prmbench_C_labels.json').read_text())}
    paths=[Path(__file__),BASE/'PROTOCOL.md',BASE/'run.py',BASE/'RESULT.json',INPUT/'SPLIT.json',INPUT/'prmbench_C_labels.json',gold_path]
    paths += [BASE/f'{b}_PREDICTIONS.npz' for b in ['processbench','prmbench']]
    protected=report['protected_inputs_and_sources'];assert report['protected_files_unchanged']
    for p,h in protected.items():assert sha(Path(p))==h,p
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    # Verify original frozen ledger, resolving only the two preserved former temp artifacts.
    ledger=[]
    for line in (FROZEN/'FREEZE_HASHES.txt').read_text().splitlines():
        m=re.match(r'^([0-9a-f]{64})\s+(.+)$',line)
        if not m:continue
        h,name=m.groups();p=Path(name)
        if not p.is_absolute():p=FROZEN/p
        if not p.exists() and '/agentS2/' in name:p=FROZEN/'dev_rule_agentS2'/name.split('/agentS2/',1)[1]
        assert p.exists() and sha(p)==h,(str(p),'frozen ledger mismatch')
        ledger.append(dict(path=str(p.relative_to(ROOT)),sha256=h))
    output=dict(status='PASS',scope='Independent audit of exactly the three saved arms, DEV only; no refit rerun or new threshold/variant.',
        source_sha256=hashes,protected_hashes_current_match=True,frozen_ledger=ledger,benchmarks={},
        caveats=['Label-informed step-feature choice, evaluated on already-inspected development data; not untouched confirmation.',
                 'Bootstrap is paired by source question group, conditional on the already-fitted maps. It does not refit or account for feature-selection uncertainty.',
                 'PRMB annotations retain the frozen in-range interpretation; 47 dev answers have 70 out-of-range indices. No labels repaired.',
                 'Exact same predictions after refit establish no effect for this run, not a guarantee for every sign flip or L-SML implementation.',
                 'Changes apply to existing step columns in both heads, after token top10 readout. Shared token risk-sign dictionary is unchanged.'])
    for bench in ['processbench','prmbench']:
        with np.load(BASE/f'{bench}_PREDICTIONS.npz',allow_pickle=False) as q:p={k:q[k] for k in q.files}
        with np.load(REPLAY/f'{bench}_dev.npz',allow_pickle=False) as q:z={k:q[k] for k in q.files}
        assert np.array_equal(p['uids'],z['uids']) and np.array_equal(p['off'],z['off'])
        assert len(set(p['uids']))==len(p['uids'])
        assert set(p['uids'])=={u for u,v in split[bench].items() if v[1]=='dev'}
        assert not set(p['uids'])&{u for u,v in split[bench].items() if v[1]=='test'}
        assert np.array_equal(z['group'],np.array([split[bench][u][0] for u in p['uids']]))
        off=p['off'];n=len(p['uids']);S=int(off[-1]);direction=np.ones(16)
        indices=[list(z['names']).index(c) for c in ['energy_innovation','top50_js']];direction[indices]=-1
        assert np.array_equal(direction,p['direction'])
        groups,gi=np.unique(z['group'],return_inverse=True);G=len(groups)
        # Independent multinomial representation of the identical seeded cluster resamples.
        selected=np.random.default_rng(20261118).integers(0,G,size=(2000,G))
        weights=np.zeros((2001,G));weights[0]=1
        for i,sel in enumerate(selected,1):np.add.at(weights[i],sel,1)
        if bench=='processbench':
            labs=np.array([gold[u]['label'] for u in p['uids']]);subs=np.array([gold[u]['subset'] for u in p['uids']])
            assert np.array_equal(labs,z['lab']) and np.array_equal(subs,z['sub'])
            assert np.array_equal(np.diff(off),np.array([gold[u]['n_steps'] for u in p['uids']]))
        else:
            err=np.zeros(S,bool);keep=np.zeros(S,bool);invalid=[]
            for u,a,b in zip(p['uids'],off[:-1],off[1:]):
                g=prgold[u];assert b-a==g['n_steps']
                err[a:b]=np.isin(np.arange(1,b-a+1),g['error_steps'])
                keep[a:b]=g['classification']!='correct'
                invalid += [(str(u),k) for k in g['error_steps'] if not 1<=k<=b-a]
            assert np.array_equal(err,z['err']) and np.array_equal(keep,z['keep'])
        tau=report['results'][bench]['tau']
        freeze_info='PHASE1_INFO.json' if bench=='processbench' else 'PRMB_PHASE1_INFO.json'
        assert tau==json.loads((FROZEN/'out'/freeze_info).read_text())['tau']
        arms={};boot={}
        for arm in ARMS:
            s1,s2=p[arm+'_score1'],p[arm+'_score2'];f=p[arm+'_final'];pred=first(f,off)
            assert np.array_equal(pred,p[arm+'_pred'])
            assert np.array_equal(gap_rule(s1,off),p[arm+'_gap'])
            assert np.array_equal(p[arm+'_gap']&(s2>tau),f)
            diffs={}
            for head in [1,2]:
                w=p[f'{arm}_weights{head}'];basew=z[f'weights{head}'];x=z[f'head{head}_input']
                effective=w*(1 if arm=='baseline' else direction)
                expected=basew if arm!='flip_refit_lsml' else basew*direction
                assert np.array_equal(w,expected),(bench,arm,head,'coefficient mismatch')
                assert np.allclose(x@effective,p[f'{arm}_score{head}'],atol=1e-9,rtol=0)
                if arm=='flip_refit_lsml':
                    assert np.array_equal(effective,basew)
                    assert np.array_equal(p[f'{arm}_score{head}'],p[f'baseline_score{head}'])
                diffs[str(head)]=float(np.max(np.abs(effective-basew)))
            if arm=='flip_refit_lsml':
                for suffix in ['final','gap','pred']:assert np.array_equal(p[arm+'_'+suffix],p['baseline_'+suffix])
            if arm=='baseline':
                assert np.array_equal(f,z['flags_final'])
                with np.load(FROZEN/f'dev_rule_agentS2/out/RULES_{bench}.npz',allow_pickle=False) as q:
                    assert np.array_equal(q['uids'],p['uids']) and np.array_equal(q['flagsC'],f)
            observed=report['results'][bench]['methods'][arm]
            if bench=='processbench':
                curves=[];by={}
                for sub in ['gsm8k','math','olympiadbench','omnimath']:
                    e=(subs==sub)&(labs>=0);c=(subs==sub)&(labs<0)
                    rows=np.column_stack([e&(pred==labs),e,c&(pred==-1),c]).astype(int)
                    grouped=np.zeros((G,4));np.add.at(grouped,gi,rows)
                    he,ne,hc,nc=(weights@grouped).T
                    ea=np.divide(he,ne,out=np.zeros_like(he),where=ne>0);ca=np.divide(hc,nc,out=np.zeros_like(hc),where=nc>0)
                    hm=np.divide(200*ea*ca,ea+ca,out=np.zeros_like(ea),where=(ea+ca)>0);curves.append(hm)
                    by[sub]=dict(error_hits=int(he[0]),n_error=int(ne[0]),clean_hits=int(hc[0]),n_clean=int(nc[0]),F1=float(hm[0]))
                    for k in ['error_hits','clean_hits','n_error','n_clean','F1']:assert abs(by[sub][k]-observed['by_subset'][sub][k])<1e-10
                curve=np.mean(curves,axis=0);metric='F1';details=dict(by_subset=by)
            else:
                stepcounts=np.column_stack([~err&~f&keep,err&~f&keep,err&f&keep,~err&f&keep]).astype(int)
                answercounts=np.add.reduceat(stepcounts,off[:-1]);grouped=np.zeros((G,4));np.add.at(grouped,gi,answercounts)
                counts=weights@grouped;curve=official_prmb(counts);metric='PRMScore'
                details=dict(valid_positive_confusion=dict(zip(['tp','fp','tn','fn'],map(int,counts[0]))))
                assert int(counts[0,2])==observed['error_flags'] and int(counts[0,3])==observed['false_flags']
            boot[arm]=curve
            assert abs(curve[0]-observed[metric])<1e-10
            interval=np.quantile(curve[1:],[.025,.975]);assert np.allclose(interval,observed[metric+'_ci95'],atol=1e-10,rtol=0)
            arms[arm]=dict(metric=metric,value=float(curve[0]),ci95=interval.tolist(),effective_weight_delta=diffs,
                changed_predictions=int((pred!=p['baseline_pred']).sum()),changed_flags=int((f!=p['baseline_final']).sum()),**details)
            assert arms[arm]['changed_flags']==observed['changed_final_flags']
            assert arms[arm]['changed_predictions']==observed['changed_answer_predictions']
        for arm in ARMS:
            delta=boot[arm]-boot['baseline'];interval=np.quantile(delta[1:],[.025,.975]);ref=report['results'][bench]['methods'][arm]['delta_vs_baseline']
            assert abs(delta[0]-ref['delta'])<1e-10 and np.allclose(interval,ref['ci95'],atol=1e-10,rtol=0)
            arms[arm]['paired_delta']=dict(value=float(delta[0]),ci95=interval.tolist())
        output['benchmarks'][bench]=dict(n_answers=n,n_steps=S,n_question_groups=G,zero_test_uid_overlap=True,
            tau=tau,refit_scores_predictions_weights_exact=True,paired_question_group_bootstrap_verified=dict(draws=2000,seed=20261118,conditional_on_fitted_maps=True),arms=arms)
        if bench=='prmbench':output['benchmarks'][bench]['annotation_indices_ignored_by_frozen_mapping']=len(invalid)
    for p,h in protected.items():assert sha(Path(p))==h,p
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel
    output['protected_checksums']=protected
    dest=HERE/'RESULT.json'
    with dest.open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    print('PASS; audit result sha256',sha(dest))
    for bench,b in output['benchmarks'].items():
        print(bench,b['n_answers'],b['n_steps'],b['n_question_groups'])
        for arm,v in b['arms'].items():print(arm,v['value'],v['paired_delta'])


if __name__=='__main__':main()

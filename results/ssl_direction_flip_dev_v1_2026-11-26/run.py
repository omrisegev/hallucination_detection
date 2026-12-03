"""Authorized development-only sign flips; pinned original fusion and GAP; no threshold tuning."""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_key,'1')
from pathlib import Path
import hashlib
import importlib
import json
import sys
import platform
import numpy as np
from scipy.stats import spearmanr

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REPLAY=ROOT/'results/ssl_feature_diagnostics_v1_2026-11-26/replay'
SNAP=REPLAY/'snapshot'
CODE=SNAP/'results/ssl_one_experiment_v1'
os.environ['HD_ROOT']=str(SNAP)
sys.path.insert(0,str(CODE))
L=importlib.import_module('ssl_lib')
assert Path(L.FU.__file__).resolve()==SNAP/'spectral_utils/fusion_utils.py'
TAU={'processbench':1.4023637527655426,'prmbench':2.035306788637433}
FLIP=('energy_innovation','top50_js')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean_json(x):
    if isinstance(x,dict):return {k:clean_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean_json(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.floating):return float(x)
    if isinstance(x,np.bool_):return bool(x)
    return x
def first(flags,off):
    return np.array([int(q[0]) if len(q:=np.flatnonzero(flags[a:b])) else -1 for a,b in zip(off[:-1],off[1:])])
def boot_weights(group):
    groups,gi=np.unique(group,return_inverse=True);rng=np.random.default_rng(20261118)
    weights=np.vstack([np.ones(len(groups)),*[np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups)) for _ in range(2000)]]).astype(float)
    return weights,gi
def ci(v):return np.percentile(v[1:],[2.5,97.5]).tolist()
def evaluate(z,flags,bw,gi):
    n=len(z['uids']);off=z['off'];pred=first(flags,off)
    out=dict(n_answers=n,n_scored_answers=int(np.add.reduceat(z['keep'].astype(int),off[:-1]).astype(bool).sum()),
             n_steps=len(flags),n_scored_steps=int(z['keep'].sum()),
             zero_flag_share=float((pred<0).mean()))
    if 'gsm8k' in set(z['sub']):
        lab=z['lab'];sub=z['sub'];G=bw.shape[1];f1=np.zeros(len(bw));ea=np.zeros(len(bw));ca=np.zeros(len(bw));out['by_subset']={}
        for s in L.SUBSETS:
            e=(sub==s)&(lab>=0);c=(sub==s)&(lab<0)
            he=np.bincount(gi[e],(pred[e]==lab[e]).astype(float),minlength=G);ne=np.bincount(gi[e],minlength=G)
            hc=np.bincount(gi[c],(pred[c]==-1).astype(float),minlength=G);nc=np.bincount(gi[c],minlength=G)
            a=100*(bw@he)/np.maximum(bw@ne,1);b=100*(bw@hc)/np.maximum(bw@nc,1)
            ff=2*a*b/np.maximum(a+b,1e-12);f1+=ff/4;ea+=a/4;ca+=b/4
            out['by_subset'][s]=dict(n_error=int(e.sum()),n_clean=int(c.sum()),error_hits=int((pred[e]==lab[e]).sum()),
                                     clean_hits=int((pred[c]==-1).sum()),error_accuracy=float(a[0]),clean_accuracy=float(b[0]),F1=float(ff[0]))
        out.update(F1=float(f1[0]),F1_ci95=ci(f1),error_accuracy=float(ea[0]),clean_accuracy=float(ca[0]),
                   first_error_hits=int(((lab>=0)&(pred==lab)).sum()),clean_hits=int(((lab<0)&(pred==-1)).sum()))
        canonical=L.pb_metrics(pred,lab,sub)
        assert abs(out['F1']-canonical['average F1'])<1e-10
        return out,dict(F1=f1,error_accuracy=ea,clean_accuracy=ca),pred
    Cn=L.counts_by_answer(z['err'],flags,z['keep'],off);Cg=np.zeros((bw.shape[1],4));np.add.at(Cg,gi,Cn)
    score=L.official_from_counts(bw@Cg)
    assert abs(score[0]-L.prmscore(z['err'],flags,z['keep'],off))<1e-10
    y=z['err'][z['keep']];f=flags[z['keep']]
    out.update(PRMScore=float(score[0]),PRMScore_ci95=ci(score),error_recall=100*float(f[y].mean()),
               false_error_rate=100*float(f[~y].mean()),error_flags=int((y&f).sum()),false_flags=int((~y&f).sum()))
    return out,dict(PRMScore=score),pred
def score_comparison(before,after):
    return dict(max_abs_delta=float(np.max(np.abs(before-after))),pearson=float(np.corrcoef(before,after)[0,1]),
                spearman=float(spearmanr(before,after).statistic),before_std=float(before.std()),after_std=float(after.std()))

def main():
    protected=[REPLAY/'PARITY.json',REPLAY/'MANIFEST.json',CODE/'ssl_lib.py',SNAP/'spectral_utils/fusion_utils.py',
               ROOT/'spectral_utils/fusion_utils.py',ROOT/'spectral_utils/external_generalization/_bank11/claude_feature_bank_v1.py',
               ROOT/'results/ssl_step_threshold_v1/FREEZE_HASHES.txt',HERE/'PROTOCOL.md',Path(__file__)]
    protected += [REPLAY/f'{b}_dev.npz' for b in TAU]
    hashes={str(p):sha(p) for p in protected}
    reference=json.loads((REPLAY/'PARITY.json').read_text())['benchmarks']
    results={}
    for bench,tau in TAU.items():
        with np.load(REPLAY/f'{bench}_dev.npz',allow_pickle=False) as f:z={k:f[k] for k in f.files}
        names=z['names'].tolist();direction=np.ones(16);direction[[names.index(n) for n in FLIP]]=-1
        X1,X2=z['head1_input'],z['head2_input'];Y1,Y2=X1*direction,X2*direction
        # Direction intervention occurs after token readout, before head normalization.
        raw_flip=z['raw']*direction
        assert np.allclose(L.r0_cols(raw_flip,z['act'],z['off']),Y1,atol=1e-12,rtol=0)
        rg=L.RankGauss(raw_flip,z['act']);assert np.allclose(rg(raw_flip,z['act']),Y2,atol=1e-12,rtol=0)
        s1,w1,m1=L.lsml_linear(X1);s2,w2,m2=L.lsml_linear(X2)
        sign2=1. if np.corrcoef(s2,s1)[0,1]>=0 else -1.;s2*=sign2;w2*=sign2
        assert np.allclose(w1,z['weights1'],atol=1e-10,rtol=0)
        assert np.allclose(w2,z['weights2'],atol=1e-10,rtol=0)
        assert np.max(abs(s1-z['score1']))<1e-9 and np.max(abs(s2-z['score2']))<1e-9
        baseline_gap=L.gap_flags(z['score1'],z['off']);baseline=baseline_gap&(z['score2']>tau)
        assert np.array_equal(baseline_gap,z['flags_gap']) and np.array_equal(baseline,z['flags_final'])
        sr1,wr1,mr1=L.lsml_linear(Y1);sr2,wr2,mr2=L.lsml_linear(Y2)
        signr2=1. if np.corrcoef(sr2,sr1)[0,1]>=0 else -1.;sr2*=signr2;wr2*=signr2
        variants={'baseline':(z['score1'],z['score2'],z['weights1'],z['weights2'],m1,m2),
                  'flip_fixed_weights':(Y1@z['weights1'],Y2@z['weights2'],z['weights1'],z['weights2'],m1,m2),
                  'flip_refit_lsml':(sr1,sr2,wr1,wr2,mr1,mr2)}
        bw,gi=boot_weights(z['group']);metrics={};boots={};arrays=dict(uids=z['uids'],off=z['off'],direction=direction)
        for name,(a,b,wa,wb,ma,mb) in variants.items():
            gap=L.gap_flags(a,z['off']);fl=gap&(b>tau)
            metric,boot,pred=evaluate(z,fl,bw,gi)
            metric.update(changed_gap_flags=int((gap!=baseline_gap).sum()),changed_final_flags=int((fl!=baseline).sum()),
                changed_answer_predictions=int((pred!=first(baseline,z['off'])).sum()),
                coefficients={f:dict(head1=float(wa[names.index(f)]),head2=float(wb[names.index(f)])) for f in FLIP},
                head1_fit=ma,head2_fit=mb,head1_score_vs_baseline=score_comparison(z['score1'],a),
                head2_score_vs_baseline=score_comparison(z['score2'],b),
                effective_weight_delta_on_original_coordinates_head1=float(np.max(abs(wa*(direction if name!='baseline' else 1)-z['weights1']))),
                effective_weight_delta_on_original_coordinates_head2=float(np.max(abs(wb*(direction if name!='baseline' else 1)-z['weights2']))))
            metrics[name]=metric;boots[name]=boot
            arrays.update({f'{name}_score1':a,f'{name}_score2':b,f'{name}_gap':gap,f'{name}_final':fl,f'{name}_pred':pred,
                           f'{name}_weights1':wa,f'{name}_weights2':wb})
        key='F1' if bench=='processbench' else 'PRMScore'
        assert abs(metrics['baseline'][key]-reference[bench]['final_metric'])<1e-10
        for name in variants:
            delta=boots[name][key]-boots['baseline'][key]
            metrics[name]['delta_vs_baseline']=dict(metric=key,delta=float(delta[0]),ci95=ci(delta))
        results[bench]=dict(tau=tau,n_question_groups=len(np.unique(z['group'])),methods=metrics,
                           baseline_replay='PASS: original fit coefficients, frozen flags, and canonical metrics',
                           raw_flip_normalization_equivalence='PASS: both inputs negate exactly within 1e-12')
        np.savez_compressed(HERE/f'{bench}_PREDICTIONS.npz',**arrays)
        print(bench,json.dumps({n:dict(metric=metrics[n][key],delta=metrics[n]['delta_vs_baseline'],coefficients=metrics[n]['coefficients'],changed=metrics[n]['changed_final_flags']) for n in variants}),flush=True)
    assert all(sha(p)==h for p,h in hashes.items()),'Protected input/source changed during run'
    result=dict(scope='Development-only, label-informed direction diagnostic; step-level flip after frozen readout; fixed tau',
                features=list(FLIP),bootstrap=dict(draws=2000,seed=20261118,unit='question group',conditional_on_fitted_maps=True),
                environment=dict(executable=sys.executable,python=platform.python_version(),numpy=np.__version__),
                protected_inputs_and_sources=hashes,protected_files_unchanged=True,results=results)
    (HERE/'RESULT.json').write_text(json.dumps(clean_json(result),indent=2,allow_nan=False)+'\n')
    print('All baseline parity, normalization, canonical metric, and frozen-file integrity checks PASS')

if __name__=='__main__':main()

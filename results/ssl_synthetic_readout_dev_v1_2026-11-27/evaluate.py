"""Open real DEV labels only after phase1 files have been frozen and verified."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import importlib.util,json,hashlib,sys
import numpy as np
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('readout_phase1',HERE/'phase1.py');P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)
E=P.A.E;L=P.L

def subset(z,mask):
    off=z['off'];rows=np.repeat(mask,np.diff(off));out={}
    for k,v in z.items():
        if k=='off':out[k]=np.r_[0,np.cumsum(np.diff(off)[mask])]
        elif np.ndim(v)>0 and len(v)==len(mask):out[k]=v[mask]
        elif np.ndim(v)>0 and len(v)==off[-1]:out[k]=v[rows]
        else:out[k]=v
    return out,rows

def bootstrap(z):
    groups,gi=np.unique(z['group'],return_inverse=True);G=len(groups);rng=np.random.default_rng(20261127)
    bw=np.vstack([np.ones(G),*[np.bincount(rng.integers(0,G,G),minlength=G) for _ in range(2000)]]).astype(float)
    valid=np.ones(len(bw),bool)
    if 'gsm8k' in set(z['sub']):
        for s in L.SUBSETS:
            for cls in (True,False):
                m=(z['sub']==s)&((z['lab']>=0)==cls)
                assert m.sum()>0,(s,cls,'official primary metric not estimable')
                counts=np.bincount(gi[m],minlength=G);valid&=(bw@counts)>0
    else:
        group_step=np.repeat(gi,np.diff(z['off']))
        for y in (True,False):
            counts=np.bincount(group_step[z['keep']&(z['err']==y)],minlength=G);valid&=(bw@counts)>0
    assert valid[0] and valid[1:].sum()>=1000
    return bw[valid],gi,dict(requested=2000,retained=int(valid[1:].sum()),discarded=int((~valid[1:]).sum()),
                           seed=20261127,unit='question group',conditional_on_all_fitted_parameters=True)

def main():
    freeze=json.loads((HERE/'PHASE1_FREEZE.json').read_text())
    assert all(P.sha(p)==h for p,h in freeze['files'].items()),'Phase1 frozen artifact changed'
    manifest=json.loads((HERE/'PHASE1_MANIFEST.json').read_text())
    assert all(P.sha(p)==h for p,h in manifest['sources'].items()),'Protected input/source changed'
    r=json.loads((HERE/'PHASE1_RESULT.json').read_text());results={}
    for bench,record in r['benchmarks'].items():
        # First point where any real correctness arrays are accessed.
        z=P.A.load_npz(P.REPLAY/f'{bench}_dev.npz');a=P.A.load_npz(HERE/f'{bench}_PHASE1.npz')
        chosen=P.A.load_npz(HERE/f'{bench}_SELECTED_INPUTS.npz')
        assert np.array_equal(z['uids'],a['uids'])
        assert np.array_equal(chosen['raw'][:,11:],z['raw'][:,11:])
        assert np.array_equal(chosen['head1_input'][:,11:],z['head1_input'][:,11:])
        assert np.array_equal(chosen['head2_input'][:,11:],z['head2_input'][:,11:])
        flags={'frozen_current':a['frozen_flags']}
        for k in ('top10_lsml','selected_lsml','top10_equal','selected_equal'):flags[k]=a[k+'_flags']
        key='F1' if bench=='processbench' else 'PRMScore';panels={}
        for scope,mask in [('evaluation_groups',a['real_fold']=='evaluation'),('full_dev',np.ones(len(z['uids']),bool))]:
            zz,rows=subset(z,mask);bw,gi,bootinfo=bootstrap(zz);scores={};boot={}
            for name,fl in flags.items():
                score,bb,_=E.evaluate(zz,fl[rows],bw,gi);scores[name]=score;boot[name]=bb[key]
            contrasts={}
            for name,base in [('selected_lsml','top10_lsml'),('selected_equal','top10_equal'),
                              ('selected_lsml','selected_equal'),('top10_lsml','top10_equal'),
                              ('selected_lsml','frozen_current')]:
                delta=boot[name]-boot[base]
                contrasts[name+'_minus_'+base]=dict(delta=float(delta[0]),ci95=E.ci(delta))
            panels[scope]=dict(n_answers=len(zz['uids']),n_question_groups=len(np.unique(zz['group'])),
                n_steps=int(zz['off'][-1]),n_official_steps=int(zz['keep'].sum()),metric=key,
                methods=scores,contrasts=contrasts,bootstrap=bootinfo)
        expected=43.6361865882606 if bench=='processbench' else 68.90994478136811
        assert abs(panels['full_dev']['methods']['frozen_current'][key]-expected)<1e-10
        # Reserved synthetic evaluation pairs: inspect only after phase1 freeze.
        old=P.A.load_npz(P.OLD/f'{bench}_SYNTHETIC.npz')
        p=dict(n_pairs=len(a['pair_family']),off=a['pair_off'],family=a['pair_family'],group=a['pair_group'])
        bp=[L.r0_cols(old['raw'],old['act'],old['off']),L.RankGauss(z['raw'],z['act'])(old['raw'],old['act'])]
        newp=[chosen['pseudo_head1_input'],chosen['pseudo_head2_input']]
        evalmask=a['pair_eligible']&(a['pair_fold']=='evaluation')
        assert all((evalmask&(p['family']==v)).sum()>0 for v in ('V3','V4'))
        heldout_signal={}
        for j,s in enumerate(record['selection']):
            polarity=s['baseline_fit_response']
            baseline=P.response([z[f'head{h}_input'][:,j] for h in (1,2)],[b[:,j] for b in bp],p,evalmask,polarity)
            learned=P.response([chosen[f'head{h}_input'][:,j] for h in (1,2)],[b[:,j] for b in newp],p,evalmask,polarity)
            ok,details=P.preserves(learned,baseline)
            heldout_signal[str(z['names'][j])]=dict(baseline=baseline,selected=learned,preservation_pass=ok,details=details)
        c=type('LengthData',(),{})();c.off=z['off']
        ll=P.A.load_npz(P.REPLAY/f'{bench}_dev_lengths.npz');c.ntok=ll['ntok']
        nuisance={}
        for f in P.FOLDS:
            projection=P.nuisance_projection(z,c,a['real_fold'],f);values={}
            for j in range(11):
                before=np.mean([P.nuisance(z[f'head{h}_input'][:,j],projection) for h in (1,2)])
                after=np.mean([P.nuisance(chosen[f'head{h}_input'][:,j],projection) for h in (1,2)])
                values[str(z['names'][j])]=dict(baseline=float(before),selected=float(after))
            nuisance[f]=dict(features=values,mean_baseline=float(np.mean([v['baseline'] for v in values.values()])),
                            mean_selected=float(np.mean([v['selected'] for v in values.values()])))
        results[bench]=dict(panels=panels,selected_readouts=record['selected'],global_revert=record['global_revert'],
                           heldout_synthetic_signal=heldout_signal,nuisance=nuisance,
                           fixed_step_channels_unchanged=True)
        print(bench,'readouts',record['selected'],flush=True)
        for scope,d in panels.items():
            print(scope,{k:round(v[key],4) for k,v in d['methods'].items()},d['contrasts']['selected_lsml_minus_top10_lsml'],flush=True)
    assert all(P.sha(p)==h for p,h in freeze['files'].items()),'Frozen phase1 changed during evaluation'
    assert all(P.sha(p)==h for p,h in manifest['sources'].items()),'Source changed during evaluation'
    primary={b:d['panels']['evaluation_groups']['contrasts']['selected_lsml_minus_top10_lsml'] for b,d in results.items()}
    passed=all(v['ci95'][0]>0 for v in primary.values())
    P.save(HERE/'RESULT.json',dict(status='PASS',benchmarks=results,primary_success=passed,
        primary_definition='Selected L-SML vs matched top10 L-SML, CI above0 on BOTH evaluation-group endpoints',
        no_new_test_access=True,frozen_source_hashes_unchanged=True,
        caveat='Development evidence; held-out SSL/calibration groups with transductive unlabeled real-dev fusion; fixed-fit bootstrap'))
    print('PASS: official scorers, baseline parity, source protection. Primary success:',passed,flush=True)

if __name__=='__main__':main()

"""Independent arithmetic verification of serialized ablation outputs."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
R=json.loads((HERE/'RESULT.json').read_text())

def f1(a,b):
    return 2*a*b/(a+b) if a+b else 0.

def first(flags,off):
    return np.array([np.flatnonzero(flags[a:b])[0] if flags[a:b].any() else -1 for a,b in zip(off[:-1],off[1:])])

def prmscore(err,flags,keep):
    tp=int((~err&~flags&keep).sum())
    fp=int((err&~flags&keep).sum())
    tn=int((err&flags&keep).sum())
    fn=int((~err&flags&keep).sum())
    return 50*(2*tp/(2*tp+fp+fn)+2*tn/(2*tn+fp+fn))

checks=[]
for bench,b in R['benchmarks'].items():
    z=np.load(ROOT/'results/ssl_feature_diagnostics_v1_2026-11-26/replay'/f'{bench}_dev.npz')
    a=np.load(HERE/f'{bench}_PREDICTIONS.npz')
    p=np.load(HERE/f'{bench}_SYNTHETIC.npz')
    assert np.array_equal(z['uids'],a['uids'])
    assert b['n_answers']==len(z['uids'])
    for name,m in b['methods'].items():
        idx=a[f'{name}_indices']
        for h in (1,2):
            x=z[f'head{h}_input'][:,idx]
            w=a[f'{name}_weights{h}']
            assert np.max(abs(x@w-a[f'{name}_score{h}']))<1e-9
            if name.startswith('equal'):
                assert np.allclose(w,np.ones(len(idx))/len(idx)* (m['head2_orientation'] if h==2 else 1))
        fl=a[f'{name}_final']
        assert np.array_equal(fl,a[f'{name}_gap']&(a[f'{name}_score2']>m['calibration']['tau']))
        pred=first(fl,z['off'])
        if bench=='processbench':
            scores=[]
            for sub in ('gsm8k','math','olympiadbench','omnimath'):
                e=(z['sub']==sub)&(z['lab']>=0)
                c=(z['sub']==sub)&(z['lab']<0)
                scores.append(f1(100*np.mean(pred[e]==z['lab'][e]),100*np.mean(pred[c]<0)))
            metric=float(np.mean(scores))
            key='F1'
        else:
            metric=prmscore(z['err'],fl,z['keep'])
            key='PRMScore'
        assert abs(metric-m[key])<1e-10
        # Independently evaluate every saved candidate threshold on synthetic labels.
        off=p['off'];kerr=p['kerr'];npair=b['n_synthetic_pairs']
        pg=a[f'{name}_pseudo_flags'];s=a[f'{name}_pseudo_s2']
        reference=s[:off[npair]][pg[:off[npair]]]
        curve=[]
        if bench=='processbench':
            maxflag=np.array([s[lo:hi][pg[lo:hi]].max() if pg[lo:hi].any() else -np.inf for lo,hi in zip(off[:-1],off[1:])])
            before=np.array([s[lo:hi-1][pg[lo:hi-1]].max() if pg[lo:hi-1].any() else -np.inf for lo,hi in zip(off[:-1],off[1:])])
            end=off[1:]-1
            for tau in m['calibration']['thresholds']:
                ss=[]
                for sub in ('gsm8k','math','olympiadbench','omnimath'):
                    c=(p['sub']==sub)&(kerr<0);w=(p['sub']==sub)&(kerr>=0)
                    ca=100*np.mean(maxflag[c]<=tau)
                    hit=pg[end[w]]&(s[end[w]]>tau)&(before[w]<=tau)
                    ss.append(f1(100*hit.mean(),ca))
                curve.append(float(np.mean(ss)))
        else:
            err=np.zeros(len(s),bool);w=kerr>=0;err[off[:-1][w]+kerr[w]]=True
            for tau in m['calibration']['thresholds']:
                curve.append(prmscore(err,pg&(s>tau),np.ones(len(s),bool)))
        assert np.allclose(curve,m['calibration']['curve'],atol=1e-10,rtol=0)
        best=np.flatnonzero(np.array(curve)>=max(curve)-1e-12)[-1]
        assert m['calibration']['beta']==m['calibration']['grid'][best]
        beta=m['calibration']['beta']
        tau=-np.inf if beta>=1 else reference.max() if beta<=0 else np.quantile(reference,1-beta)
        assert tau==m['calibration']['tau']
        checks.append(dict(benchmark=bench,method=name,real_metric=metric,
                           all_101_synthetic_thresholds_verified=True))
for p,h in R['protected_inputs_and_sources'].items():
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
out=dict(status='PASS',n_methods_checked=len(checks),n_threshold_metrics_checked=101*len(checks),
         checks=checks,protected_files_unchanged=True)
(HERE/'VERIFY.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

"""Independent mathematical contract checks, not a threshold experiment."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent


def auc(y,s):
    y=np.asarray(y,bool);s=np.asarray(s,float);p=int(y.sum());n=len(y)-p
    assert p and n
    return float((rankdata(s)[y].sum()-p*(p+1)/2)/(p*n))


def rg(ref,x):
    ref=np.sort(np.asarray(ref,float));x=np.asarray(x,float);n=len(ref)
    mid=(np.searchsorted(ref,x,'left')+np.searchsorted(ref,x,'right'))/2
    return ndtri(np.clip(mid/n,.5/n,1-.5/n))


def main():
    y=np.array([0,1,0,1],bool);x=np.array([0.,1.,100.,101.])
    az=np.r_[(x[:2]-x[:2].mean())/x[:2].std(),(x[2:]-x[2:].mean())/x[2:].std()]
    assert auc(y[:2],x[:2])==auc(y[:2],az[:2])==1
    assert auc(y[2:],x[2:])==auc(y[2:],az[2:])==1
    assert auc(y,x)==.75 and auc(y,az)==1
    assert auc(y,x)==auc(y,rg(x,x))
    assert abs(auc(y,-x)-(1-auc(y,x)))<1e-15
    ref=np.array([-2.,-1.,0.,1.,2.]);application=np.array([-100.,-50.,-.8,-.2,3.,5.])
    transformed=rg(ref,application)
    assert np.all(np.diff(transformed)>=0)
    assert transformed[0]==transformed[1] and transformed[2]==transformed[3] and transformed[4]==transformed[5]
    tail_y=[0,1];assert auc(tail_y,application[:2])==1 and auc(tail_y,transformed[:2])==.5
    within_y=[0,1];assert auc(within_y,application[2:4])==1 and auc(within_y,transformed[2:4])==.5
    # Inactive zero is not an observation from the same monotonic transform.
    digit_raw=np.array([0.,.1,.2]);digit_z=np.array([0.,-1.,1.]);digit_y=[0,1,0]
    assert auc(digit_y,digit_raw)!=auc(digit_y,digit_z)
    out=dict(status='PASS: mathematical fixtures only; actual worker exports not yet audited',
        pooled_answer_z_counterexample=dict(raw_auc=auc(y,x),answer_z_auc=auc(y,az),within_answer_AUCs=[1,1]),
        fitted_reference_rankgauss=dict(raw=application.tolist(),transformed=transformed.tolist(),
            note='New ties inside reference gaps as well as outside reference range; AUC may change in either case.'),
        digit_inactive_counterexample=dict(raw_auc=auc(digit_y,digit_raw),masked_z_auc=auc(digit_y,digit_z)),
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'REQUIREMENTS.json']})
    with (HERE/'INVARIANTS.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()

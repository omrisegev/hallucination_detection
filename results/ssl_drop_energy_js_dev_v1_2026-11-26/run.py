"""Matched 14/16-feature dev ablation with original synthetic calibration."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(key, '1')
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPLAY = ROOT/'results/ssl_feature_diagnostics_v1_2026-11-26/replay'
SNAP = REPLAY/'snapshot'
os.environ['HD_ROOT'] = str(SNAP)
sys.path.insert(0, str(SNAP/'results/ssl_one_experiment_v1'))
import ssl_lib as L
import ssl_data as D
import run_analysis as RA

spec = importlib.util.spec_from_file_location('prior_dev_eval', ROOT/'results/ssl_direction_flip_dev_v1_2026-11-26/run.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
assert E.L is L and Path(L.FU.__file__).resolve() == SNAP/'spectral_utils/fusion_utils.py'
DROP = ('energy_innovation', 'top50_js')
GRID = np.round(np.arange(0, 1.0001, .01), 2)
REF = ROOT/'results/ssl_step_threshold_v1/dev_rule_agentS2/out'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def original_pool(bench, z, split):
    # Already-dev-sliced input, so no test telemetry is opened.
    f = load_npz(REPLAY/'dev_inputs/steps'/f'STEPS_{bench}_C.npz')
    assert np.array_equal(f['uids'], z['uids'])
    assert set(split[bench][u][1] for u in f['uids']) == {'dev'}
    assert f['nonempty'].all() if bench == 'processbench' else True
    p = D.Pool()
    p.bench, p.V = bench, 'C'
    p.uids, p.parent, p.off = f['uids'], f['uids'].copy(), f['offsets']
    p.group = z['group']
    p.side = np.full(len(p.uids), 'dev')
    p.hard, p.step5 = f['stats'].astype(float), f['step5'].astype(float)
    p.nonempty, p.act = f['nonempty'], f['digit_active']
    assert np.array_equal(p.off, z['off'])
    assert np.array_equal(D.readout(p), z['raw'])
    return p


def prefixes(items, bench):
    p = D.Pool()
    p.bench, p.V = bench, 'PSEUDO'
    for name in ('hard','step5','act','nonempty'):
        setattr(p, name, np.concatenate([getattr(q,name)[q.off[j]:q.off[j]+k+1] for q,j,k in items]))
    p.off = np.r_[0,np.cumsum([k+1 for _,_,k in items])].astype(np.int64)
    raw = D.readout(p)
    # Same prefix-local restandardization of realized_z as the frozen builder.
    for a,b in zip(p.off[:-1],p.off[1:]):
        v = raw[a:b,11]
        m = np.isfinite(v)
        if not m.any():
            continue
        mu,sd = v[m].mean(),v[m].std()
        raw[a:b,11] = np.where(m,(v-mu)/sd if sd>1e-12 else 0.,v)
    assert np.isfinite(raw).all()
    return p,raw


def build_synthetic(bench,z,split):
    c = original_pool(bench,z,split)
    items_c,items_w,parents,ks,families = [],[],[],[],[]
    for family in ('V3','V4'):
        p = D.load_pool(HERE/'inputs',bench,family,split)
        assert set(p.side) == {'dev'}
        p,dropped = RA.aligned(p,c)
        assert dropped == 0
        parent_indices = RA.parent_index(p,c)
        for j in range(p.n):
            k = int(p.k[j])
            if k<1:
                continue
            items_c.append((c,parent_indices[j],k))
            items_w.append((p,j,k))
            parents.append(p.parent[j])
            ks.append(k)
            families.append(family)
    pc,rc = prefixes(items_c,bench)
    pw,rw = prefixes(items_w,bench)
    n = len(ks)
    off = np.r_[0,np.cumsum(np.r_[np.array(ks)+1,np.array(ks)+1])].astype(np.int64)
    raw = np.r_[rc,rw]
    act = np.r_[pc.act,pw.act]
    parent = np.tile(parents,2)
    kerr = np.r_[np.full(n,-1),ks]
    family = np.tile(families,2)
    sub = np.array([u.rsplit('-',1)[0] for u in parent])
    original = load_npz(REF/f'RULES_{bench}.npz')
    assert np.array_equal(kerr,original['pseudo_kerr'])
    assert np.array_equal(np.diff(off),original['pseudo_len'])
    assert np.array_equal(parent,original['pseudo_parent'])
    assert np.array_equal(family,original['pseudo_family'])
    np.savez_compressed(HERE/f'{bench}_SYNTHETIC.npz',raw=raw,act=act,off=off,
                        parent=parent,kerr=kerr,family=family,sub=sub)
    return dict(raw=raw,act=act,off=off,kerr=kerr,sub=sub,parent=parent,
                family=family,n_pairs=n),original


def pseudo_metric(bench,flags,p):
    if bench == 'processbench':
        return L.pb_metrics(L.pb_predict(flags,p['off']),p['kerr'],p['sub'])['average F1']
    err = np.zeros(len(flags),bool)
    w = p['kerr']>=0
    err[p['off'][:-1][w]+p['kerr'][w]] = True
    return L.prmscore(err,flags,np.ones(len(flags),bool),p['off'])


def calibrate(bench,gap,s2,p):
    nc = p['off'][p['n_pairs']]
    ref = s2[:nc][gap[:nc]]
    assert len(ref)>0 and np.isfinite(ref).all()
    taus = np.array([-np.inf if b>=1 else ref.max() if b<=0 else np.quantile(ref,1-b) for b in GRID])
    curve = np.array([pseudo_metric(bench,gap&(s2>t),p) for t in taus])
    chosen = np.flatnonzero(curve>=curve.max()-1e-12)[-1]
    return dict(beta=float(GRID[chosen]),tau=float(taus[chosen]),
                synthetic_metric=float(curve[chosen]),grid=GRID.tolist(),curve=curve.tolist(),
                thresholds=taus.tolist(),n_reference_steps=len(ref))


def main():
    protected = [Path(__file__),HERE/'PROTOCOL.md',ROOT/'spectral_utils/fusion_utils.py',
                 SNAP/'spectral_utils/fusion_utils.py',ROOT/'results/ssl_step_threshold_v1/FREEZE_HASHES.txt',
                 ROOT/'spectral_utils/external_generalization/_bank11/claude_feature_bank_v1.py']
    for b in ('processbench','prmbench'):
        protected += [REPLAY/f'{b}_dev.npz',REF/f'RULES_{b}.npz',
                      REPLAY/'dev_inputs/steps'/f'STEPS_{b}_C.npz']
    protected += list((HERE/'inputs').rglob('*.npz'))+list((HERE/'inputs').rglob('*.json*'))
    protected += list((SNAP/'results/ssl_one_experiment_v1').glob('*.py'))
    hashes = {str(p):sha(p) for p in protected}
    split = json.loads((REPLAY/'dev_inputs/inputs/SPLIT.json').read_text())
    auc_rows = list(csv.DictReader((REPLAY.parent/'features/feature_metrics.csv').open()))
    result = dict(scope='Label-informed feature-removal dev diagnostic; real labels used only for evaluation',
                  removed=list(DROP),bootstrap=dict(draws=2000,seed=20261118,unit='question group',
                  conditional_on_fitted_parameters=True),benchmarks={})
    for bench in ('processbench','prmbench'):
        print('Building identical synthetic pairs:',bench,flush=True)
        z = load_npz(REPLAY/f'{bench}_dev.npz')
        names = z['names'].astype(str).tolist()
        p,original = build_synthetic(bench,z,split)
        x1p = L.r0_cols(p['raw'],p['act'],p['off'])
        rg = L.RankGauss(z['raw'],z['act'])
        assert np.allclose(rg(z['raw'],z['act']),z['head2_input'],atol=1e-12,rtol=0)
        x2p = rg(p['raw'],p['act'])
        arrays = dict(uids=z['uids'],off=z['off'],names=z['names'])
        methods,boots = {},{}
        bw,gi = E.boot_weights(z['group'])
        metric = 'F1' if bench=='processbench' else 'PRMScore'
        for size in (16,14):
            idx = np.array([i for i,n in enumerate(names) if size==16 or n not in DROP])
            for fusion in ('lsml','equal'):
                name = f'{fusion}_{size}'
                x1,x2 = z['head1_input'][:,idx],z['head2_input'][:,idx]
                if fusion=='lsml':
                    s1,w1,m1 = L.lsml_linear(x1)
                    s2,w2,m2 = L.lsml_linear(x2)
                else:
                    w1 = np.full(size,1/size)
                    w2 = w1.copy()
                    s1,s2 = x1.mean(1),x2.mean(1)
                    m1=m2=dict(method='arithmetic mean of identical normalized columns')
                orient = 1. if np.corrcoef(s1,s2)[0,1]>=0 else -1.
                s2,w2 = s2*orient,w2*orient
                if name=='lsml_16':
                    assert np.allclose(w1,z['weights1'],atol=1e-10,rtol=0)
                    assert np.allclose(w2,z['weights2'],atol=1e-10,rtol=0)
                    assert np.allclose(s1,z['score1'],atol=1e-9,rtol=0)
                    assert np.allclose(s2,z['score2'],atol=1e-9,rtol=0)
                # Apply the same summation order as fitting; mean uses mean in both pools.
                ps1 = x1p[:,idx]@w1 if fusion=='lsml' else x1p[:,idx].mean(1)
                ps2 = x2p[:,idx]@w2 if fusion=='lsml' else orient*x2p[:,idx].mean(1)
                pgap = L.gap_flags(ps1,p['off'])
                if name=='lsml_16':
                    assert np.array_equal(pgap,original['pseudo_flags'])
                    assert np.allclose(ps2,original['pseudo_sg'],atol=1e-9,rtol=0)
                cal = calibrate(bench,pgap,ps2,p)
                gap = L.gap_flags(s1,z['off'])
                final = gap&(s2>cal['tau'])
                if name=='lsml_16':
                    assert abs(cal['tau']-E.TAU[bench])<1e-10
                    assert np.array_equal(final,z['flags_final'])
                    assert np.array_equal(gap,z['flags_gap'])
                ev,boot,pred = E.evaluate(z,final,bw,gi)
                bare,_,_ = E.evaluate(z,gap,bw,gi)
                ev.update(calibration=cal,n_features=size,features=[names[i] for i in idx],
                          weights1=w1.tolist(),weights2=w2.tolist(),head1_fit=m1,head2_fit=m2,
                          head2_orientation=orient,head1_only_metric=bare[metric])
                methods[name],boots[name] = ev,boot
                for key,val in dict(score1=s1,score2=s2,gap=gap,final=final,pred=pred,
                                    weights1=w1,weights2=w2,indices=idx,pseudo_flags=pgap,pseudo_s2=ps2).items():
                    arrays[f'{name}_{key}'] = val
                print(bench,name,metric,ev[metric],'beta',cal['beta'],'tau',cal['tau'],flush=True)
        contrasts = {}
        for a,b in [('lsml_14','lsml_16'),('equal_14','equal_16'),('lsml_14','equal_14'),('lsml_16','equal_16')]:
            diff = boots[a][metric]-boots[b][metric]
            contrasts[f'{a}_minus_{b}'] = dict(delta=float(diff[0]),ci95=E.ci(diff))
        domain = 'ALL' if bench=='processbench' else 'prmbench'
        au = {r['feature']:float(r['mean']) for r in auc_rows if r['bench']==bench and r['domain']==domain
              and r['representation']=='raw' and r['statistic']=='onset_auc'}
        result['benchmarks'][bench] = dict(n_answers=len(z['uids']),n_steps=len(z['raw']),
                    n_question_groups=len(np.unique(z['group'])),n_synthetic_pairs=p['n_pairs'],
                    synthetic_family_counts={v:int((p['family'][:p['n_pairs']]==v).sum()) for v in ('V3','V4')},
                    methods=methods,contrasts=contrasts,original_feature_auc=au,
                    parity='PASS: original fits, synthetic ordering/scores/flags, calibrated tau, real flags')
        np.savez_compressed(HERE/f'{bench}_PREDICTIONS.npz',**arrays)
    assert all(sha(k)==v for k,v in hashes.items()),'Protected source/input changed during run'
    result['protected_inputs_and_sources']=hashes
    result['protected_files_unchanged']=True
    (HERE/'RESULT.json').write_text(json.dumps(E.clean_json(result),indent=2)+'\n')
    print('PASS: parity, full-dev metrics, canonical scorers, and protected input hashes',flush=True)


if __name__=='__main__':
    main()

"""Replay the frozen standalone dev feature recipe; no selection or new thresholds.

Only this replay directory is writable. Original source files are restored byte
for byte from a pinned Git commit. Inputs are masked to dev before the archived
loader sees features or labels; original full inputs remain untouched.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_name, '1')
import ast
import hashlib
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = HERE.parent/'inputs'
SNAPSHOT = HERE/'snapshot'
DEV = HERE/'dev_inputs'
COMMIT = '4acda6f6ea6ac7872d5192a5914d94afbeb9b7b6'
REFERENCE = 'origin/claude/ssl-one-experiment-2026-11-18'
ARCHIVE_DIR = 'results/ssl_one_experiment_v1'
SOURCE_NAMES = [f'{ARCHIVE_DIR}/{n}.py' for n in ('ssl_lib', 'ssl_data', 'ssl_stages', 'run_analysis')]
SOURCE_NAMES += ['spectral_utils/fusion_utils.py', f'{ARCHIVE_DIR}/extract_steps.py']
SOURCE_NAMES += [f'spectral_utils/{n}.py' for n in ('streaming_utils','feature_utils','feature_contract')]
FROZEN = ROOT/'results/ssl_step_threshold_v1/dev_rule_agentS2/out'
GOLD = ROOT/'results/prm_boost_processbench_v1/local/processbench_gold.json'
EXPECTED = {'processbench': (1695,12703,'F1'), 'prmbench': (3499,47593,'PRMScore')}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for b in iter(lambda: fh.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def git(*args, text=True):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=text)


def restore():
    assert git('rev-parse',REFERENCE).strip()==COMMIT, 'Pinned source ref changed; stop'
    out = {}
    for rel in SOURCE_NAMES:
        data = git('show',f'{COMMIT}:{rel}',text=False)
        dest = SNAPSHOT/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            assert dest.read_bytes()==data, f'Snapshot was edited: {rel}'
        else:
            dest.write_bytes(data)
        out[rel] = dict(git_blob=git('rev-parse',f'{COMMIT}:{rel}').strip(),
                        sha256=sha(dest),bytes=len(data))
    # Pin even the relative dependency used by a non-replayed optional streaming path.
    tree = ast.parse((SNAPSHOT/'spectral_utils/fusion_utils.py').read_text())
    imports = []
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom):
            if node.level:
                rel = 'spectral_utils/'+node.module.replace('.','/')+'.py'
                assert node.level==1 and rel in SOURCE_NAMES, f'Unpinned relative dependency: {rel}'
            imports.append(node.module)
        elif isinstance(node,ast.Import):
            imports.extend(n.name for n in node.names)
    assert not any(n.startswith('spectral_utils') for n in imports), imports
    return out,sorted(set(imports))


def prepare_dev(split):
    """Immediately slice every answer/step array; only dev metadata is written."""
    all_dev = {}
    mask_proof = {}
    (DEV/'steps').mkdir(parents=True,exist_ok=True)
    (DEV/'inputs').mkdir(exist_ok=True)
    for bench in EXPECTED:
        with np.load(INPUT/'steps'/f'STEPS_{bench}_C.npz',allow_pickle=False) as z:
            uids = z['uids'].astype(str)
            off = z['offsets'].astype(np.int64)
            mask = np.array([split[bench][u][1]=='dev' for u in uids])
            assert len(set(uids))==len(uids)
            assert set(uids)==set(split[bench])
            dev_uids = uids[mask]
            test_uids = set(uids[~mask])
            rows = np.concatenate([np.arange(a,b) for a,b,yes in zip(off[:-1],off[1:],mask) if yes])
            fields = dict(uids=dev_uids, offsets=np.r_[0,np.cumsum(np.diff(off)[mask])].astype(np.int64))
            for k in ('nonempty','ntok','nchar','top','stats','step5','digit_active'):
                # No downstream readout, fit, or label access before dev slicing.
                fields[k] = z[k][rows]
            for k in ('stat_names','tok_names','step_names','info'):
                fields[k] = z[k]
            assert json.loads(str(fields['info']))['gate']['status']=='PASS'
            np.savez_compressed(DEV/'steps'/f'STEPS_{bench}_C.npz',**fields)
            all_dev[bench] = {u:split[bench][u] for u in dev_uids}
            assert not (set(dev_uids)&test_uids)
            mask_proof[bench] = dict(n_input_answers=len(uids),n_dev_answers=len(dev_uids),
                n_discarded_test_answers=int((~mask).sum()),n_retained_steps=len(rows),
                zero_test_uid_overlap=True, all_dev_sides=all(x[1]=='dev' for x in all_dev[bench].values()),
                dev_uids_sha256=hashlib.sha256(json.dumps(dev_uids.tolist(),separators=(',',':')).encode()).hexdigest())
    write_json(DEV/'inputs/SPLIT.json',all_dev)
    # Filter at the metadata read boundary; no test labels are attached to any pool.
    gold_dev = [r for r in json.loads(GOLD.read_text()) if r['uid'] in all_dev['processbench']]
    labels_dev = [r for r in json.loads((INPUT/'metadata/prmbench_C_labels.json').read_text())
                  if r['idx'] in all_dev['prmbench']]
    assert len(gold_dev)==1695 and len(labels_dev)==3499
    write_json(DEV/'inputs/processbench_gold.json',gold_dev)
    write_json(DEV/'inputs/prmbench_C_labels.json',labels_dev)
    return all_dev,gold_dev,labels_dev,mask_proof


def replay(bench, split, gold, labels, D, L, S, RA):
    C = D.load_pool(DEV,bench,'C',split,gold,labels)
    assert set(C.side)=={'dev'}
    assert (C.n,int(C.off[-1]))==EXPECTED[bench][:2]
    with np.load(FROZEN/f'RULES_{bench}.npz',allow_pickle=False) as r:
        expected_uids = r['uids'].astype(str)
        expected_final = r['flagsC'].astype(bool)
    assert np.array_equal(C.uids,expected_uids), f'{bench}: dev UID order mismatch'
    raw = D.readout(C)
    ev,score1,gap,X1 = S.step_eval(C,raw)
    W1 = np.array(ev['W'],dtype=float)
    AM = S.AnswerModel(C,raw,score1)
    X2 = AM.rg(raw,C.act)
    sign2 = 1. if np.corrcoef(AM.sg_C,score1)[0,1]>=0 else -1.
    W2 = sign2*np.asarray(AM.Wg)
    score2 = sign2*AM.sg_C
    # Fixed already-frozen thresholds only; no recomputation/selection/grid.
    info_name = 'PHASE1_INFO.json' if bench=='processbench' else 'PRMB_PHASE1_INFO.json'
    info = json.loads((ROOT/'results/ssl_step_threshold_v1/out'/info_name).read_text())
    final = gap & (score2>info['tau'])
    assert np.array_equal(final,expected_final), f'{bench}: frozen flagsC mismatch; STOP'
    metric_key = EXPECTED[bench][2]
    evaluated = RA.score_flags(C,final)
    no_filter = RA.score_flags(C,gap)
    recorded = json.loads((FROZEN/'EVAL.json').read_text())[bench]['arms']
    assert abs(evaluated[metric_key]-recorded['C'][metric_key])<=5.00001e-5, (bench,evaluated,recorded['C'])
    assert abs(no_filter[metric_key]-recorded['no_gate'][metric_key])<=5.00001e-5
    contrib1,contrib2 = X1*W1,X2*W2
    intercept1,intercept2 = 0.,0.
    e1 = float(np.max(np.abs(contrib1.sum(1)+intercept1-score1)))
    e2 = float(np.max(np.abs(contrib2.sum(1)+intercept2-score2)))
    assert max(e1,e2)<=1e-9, (bench,e1,e2)
    assert np.max(np.abs(X1@W1-score1))<=1e-9
    assert np.max(np.abs(X2@W2-score2))<=1e-9
    if bench=='processbench':
        lab = C.lab
        err = C.wrong_step.copy()  # FIRST ERROR ONLY. Post-error steps are unlabelled.
        keep = np.ones(C.off[-1],bool)
        generator = np.array([gold[u]['generator'] for u in C.uids])
        extras = dict(sub=C.sub,classification=np.full(C.n,''))
    else:
        err,keep = C.err,C.keep
        lab = np.array([int(np.flatnonzero(err[a:b])[0]) if err[a:b].any() else -1
                        for a,b in zip(C.off[:-1],C.off[1:])],dtype=np.int64)
        generator = np.full(C.n,'')
        extras = dict(classification=C.cls,sub=np.full(C.n,''))
    arrays = dict(names=np.array(L.N16),uids=C.uids,off=C.off,group=C.group,generator=generator,
        lab=lab,err=err.astype(bool),keep=keep.astype(bool),act=C.act.astype(bool),raw=raw,
        head1_input=X1,head2_input=X2,contrib1=contrib1,contrib2=contrib2,
        intercept1=np.array(intercept1),intercept2=np.array(intercept2),score1=score1,score2=score2,
        flags_gap=gap.astype(bool),flags_final=final.astype(bool),weights1=W1,weights2=W2,**extras)
    for k in ('raw','head1_input','head2_input','contrib1','contrib2'):
        assert arrays[k].shape==(C.off[-1],16) and np.isfinite(arrays[k]).all(), (bench,k)
    assert arrays['act'].shape==(C.off[-1],3)
    assert np.array_equal(arrays['keep'],np.repeat(C.cls!='correct',np.diff(C.off))) if bench=='prmbench' else arrays['keep'].all()
    parity = dict(status='PASS',n_answers=C.n,n_steps=int(C.off[-1]),exact_dev_uid_order=True,
        exact_frozen_flagsC=True, no_test_uids=True, metric_key=metric_key,
        final_metric=evaluated[metric_key],recorded_final_metric=recorded['C'][metric_key],
        no_filter_metric=no_filter[metric_key],recorded_no_filter_metric=recorded['no_gate'][metric_key],
        tau_replayed=info['tau'],beta_replayed=info['beta'],head2_global_sign=sign2,
        contribution_max_abs_error_head1=e1,contribution_max_abs_error_head2=e2,
        n_kept_steps=int(keep.sum()),n_excluded_control_steps=int((~keep).sum()),
        n_control_answers=int((C.cls=='correct').sum()) if bench=='prmbench' else 0,
        head1_fit=ev['lsml'],head2_fit=AM.gmeta)
    return arrays,parity


def main():
    HERE.mkdir(parents=True,exist_ok=True)
    sources,third_party = restore()
    manifest_path = INPUT/'DOWNLOAD_MANIFEST.json'
    download = json.loads(manifest_path.read_text())
    inputs = {}
    for entry in download['files']:
        p = Path(entry['local'])
        assert p.is_relative_to(INPUT)
        assert p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'], str(p)
        inputs[str(p)] = dict(sha256=sha(p),bytes=p.stat().st_size)
    for p in [manifest_path,GOLD,FROZEN/'EVAL.json',*(FROZEN/f'RULES_{b}.npz' for b in EXPECTED),
              *(ROOT/'results/ssl_step_threshold_v1/out'/n for n in ('PHASE1_INFO.json','PRMB_PHASE1_INFO.json'))]:
        inputs[str(p)] = dict(sha256=sha(p),bytes=p.stat().st_size)
    split = json.loads((INPUT/'metadata/SPLIT.json').read_text())
    masked,gold_dev,labels_dev,proof = prepare_dev(split)
    del split
    os.environ['HD_ROOT'] = str(SNAPSHOT)
    sys.path.insert(0,str(SNAPSHOT/ARCHIVE_DIR))
    L = importlib.import_module('ssl_lib')
    D = importlib.import_module('ssl_data')
    S = importlib.import_module('ssl_stages')
    RA = importlib.import_module('run_analysis')
    assert Path(L.FU.__file__).resolve()==SNAPSHOT/'spectral_utils/fusion_utils.py'
    assert all(Path(m.__file__).resolve().is_relative_to(SNAPSHOT) for m in (L,D,S,RA))
    gold = {r['uid']:r for r in gold_dev}
    labels = labels_dev
    exported,parity = {},{}
    for bench in EXPECTED:
        print(f'Replaying frozen dev recipe: {bench}',flush=True)
        exported[bench],parity[bench] = replay(bench,masked,gold,labels,D,L,S,RA)
        print(bench,json.dumps(parity[bench]),flush=True)
    # Commit the feature exports only after BOTH benchmarks pass all parity gates.
    for bench,arrays in exported.items():
        p = HERE/f'{bench}_dev.npz'
        np.savez_compressed(p,**arrays)
        with np.load(p,allow_pickle=False) as z:
            for k,v in arrays.items():
                assert np.array_equal(z[k],v), (bench,k,'serialization mismatch')
    for p,meta in inputs.items():
        assert sha(p)==meta['sha256'], f'Input mutated during replay: {p}'
    write_json(HERE/'PARITY.json',dict(status='PASS',scope='Exact frozen recipe replay; no method or threshold variants',
        development_masking=proof,benchmarks=parity))
    output = {}
    for bench,arrays in exported.items():
        p = HERE/f'{bench}_dev.npz'
        output[p.name] = dict(sha256=sha(p),bytes=p.stat().st_size,
            arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in arrays.items()})
    write_json(HERE/'MANIFEST.json',dict(status='PASS',original_ref=REFERENCE,commit=COMMIT,
        source_snapshot=sources,fusion_external_imports=third_party,input_sources=inputs,
        exporter_sha256=sha(__file__),parity_sha256=sha(HERE/'PARITY.json'),exports=output,
        python=sys.executable,python_version=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        command=f'{ROOT}/.venv/bin/python -B {__file__}',
        scope='Standalone telemetry only; dev only; frozen fitting recipe and final flags replay, no variants, no selection, no test exports',
        contract=dict(names=L.N16,digit_act_names=L.DIG,
            raw='Archived hard-top10 token channels (risk-oriented by source extractor) + verbatim STEP5; no extra column sign flip',
            head1_input='Archived R0: within-answer z; digit-active rows only in digit columns',
            head2_input='Archived dev-fitted RankGauss of raw; digit-active rows only',
            contribution='contribK=headK_input*weightsK; sum(axis=1)+scalar interceptK=scoreK to absolute <=1e-9',
            weights='One fixed length-16 vector per head per benchmark; head2 global sign absorbed; scalar intercepts zero',
            lab='Zero-based first error or -1 for no error; PRMB first of possibly multiple errors',
            err='PB first-error indicator only, NOT cumulative post-error targets; PRMB all annotated error steps',
            keep='PB all steps True (post-error steps still unlabelled); PRMB classification!=correct excludes official controls',
            act='Digit applicability only, not correctness/keep mask',
            generator='Exact authoritative PB gold string; PRMB empty unknown',
            test_mask='All NPZ answer/step rows sliced to dev before archived loader; gold/labels immediately filtered to dev at read boundary')))
    print('PASS: both dev feature exports ready; manifest and parity written',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write_json(HERE/'PARITY_FAILURE.json',dict(status='FAIL_STOP',error_type=type(exc).__name__,message=str(exc)))
        raise

"""Export existing dev-only step lengths; preserve all released feature hashes."""
from pathlib import Path
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    stable = [HERE/f'{b}_dev.npz' for b in ('processbench','prmbench')]
    stable += [HERE/n for n in ('MANIFEST.json','PARITY.json','export_dev.py')]
    before = {str(p):sha(p) for p in stable}
    outputs = {}
    for bench in ('processbench','prmbench'):
        src = HERE/'dev_inputs/steps'/f'STEPS_{bench}_C.npz'
        with np.load(src,allow_pickle=False) as z, np.load(HERE/f'{bench}_dev.npz',allow_pickle=False) as f:
            assert np.array_equal(z['uids'],f['uids'])
            ne = z['nonempty'].astype(bool)
            keep = ne if bench=='processbench' else np.ones(len(ne),bool)
            lengths = np.add.reduceat(keep.astype(int),z['offsets'][:-1])
            off = np.r_[0,np.cumsum(lengths)]
            assert np.array_equal(off,f['off'])
            ntok,nchar = z['ntok'][keep],z['nchar'][keep]
            assert len(ntok)==len(nchar)==int(f['off'][-1])
            assert (ntok>=0).all() and (nchar>=0).all()
            arrays = dict(uids=f['uids'],off=off,step_length=ntok,ntok=ntok,nchar=nchar,
                          step_length_units=np.array('tokens_after_mask1'),
                          nchar_units=np.array('stored_character_count'))
            out = HERE/f'{bench}_dev_lengths.npz'
            np.savez_compressed(out,**arrays)
            with np.load(out,allow_pickle=False) as check:
                assert all(np.array_equal(check[k],v) for k,v in arrays.items())
            outputs[bench] = dict(path=str(out),sha256=sha(out),bytes=out.stat().st_size,
                source_path=str(src),source_sha256=sha(src),n_answers=len(f['uids']),n_steps=len(ntok),
                ntok_min=int(ntok.min()),ntok_max=int(ntok.max()),
                nchar_min=int(nchar.min()),nchar_max=int(nchar.max()),
                n_zero_token_steps=int((ntok==0).sum()),n_zero_character_steps=int((nchar==0).sum()))
    assert all(sha(Path(p))==h for p,h in before.items()), 'Released feature artifact changed'
    manifest = dict(status='PASS',scope='Existing dev-only lengths; no fitting, labels, thresholds, or variants',
        exporter_sha256=sha(Path(__file__)),outputs=outputs,unchanged_released_sha256=before,
        units=dict(step_length='Token span length b-a after archived mask1 (forced token 0 dropped); identical to ntok',
                   nchar='Stored raw telemetry nchar count copied verbatim by archived extractor; not recounted from text'),
        source_lines=dict(path=str(HERE/'snapshot/results/ssl_one_experiment_v1/extract_steps.py'),
                          token_lengths_line=71,character_counts_line=72),
        caveat='Actual available step-token count is distinct from answer step count or relative position. PRMB nchar zero is retained, not treated as missing.')
    (HERE/'LENGTHS_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()

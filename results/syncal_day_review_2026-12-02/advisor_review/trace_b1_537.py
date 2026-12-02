"""Q3 dynamic check for Step 537 Stage B1 arms: re-run stageB1_arms.run(bench) with lib.HERE redirected to scratch,
logging every file open and npz member read; compare the regenerated FROZEN_<bench>_dev.npz arrays with the frozen
ones. Writes only to the scratch folder."""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile

OUT = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
           '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review/b1_rerun')
SRC = Path('/Users/osegev/Desktop/hallucination_detection/results/ssl_step0_stable_partition_v1_2026-12-02')
LOG = []
_orig = NpzFile.__getitem__


def _getitem(self, key):
    LOG.append(('npz', getattr(self.zip, 'filename', '?'), key))
    return _orig(self, key)


NpzFile.__getitem__ = _getitem


def _hook(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, Path)):
        LOG.append(('open', str(args[0]), str(args[1]) if len(args) > 1 else ''))


sys.addaudithook(_hook)
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
shutil.copy(SRC / 'stageA_design.json', OUT / 'stageA_design.json')
sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location('b1_arms_trace', SRC / 'stageB1_arms.py')
B1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B1)
B1.lib.HERE = OUT
result = {}
for bench in sys.argv[1:] or ('processbench', 'prmbench'):
    B1.run(bench)
    a = np.load(SRC / f'FROZEN_{bench}_dev.npz', allow_pickle=False)
    b = np.load(OUT / f'FROZEN_{bench}_dev.npz', allow_pickle=False)
    same = {k: bool(np.array_equal(_orig(a, k), _orig(b, k), equal_nan=a[k].dtype.kind == 'f')) for k in a.files}
    result[bench] = dict(n_arrays=len(same), all_equal=all(same.values()), differing=[k for k, v in same.items() if not v],
                         sha_old=hashlib.sha256((SRC / f'FROZEN_{bench}_dev.npz').read_bytes()).hexdigest()[:16],
                         sha_new=hashlib.sha256((OUT / f'FROZEN_{bench}_dev.npz').read_bytes()).hexdigest()[:16])
LABEL_FILES = ('gold', 'prmbench_C_labels')
label_opens = sorted({p for t, p, m in LOG if t == 'open' and any(h in p for h in LABEL_FILES)})
label_keys = sorted({(Path(f).name, k) for t, f, k in LOG if t == 'npz' and k in ('lab', 'err', 'keep', 'classification')})
npz_keys = sorted({(Path(f).name, k) for t, f, k in LOG if t == 'npz'})
rep = dict(result=result, label_file_opens=label_opens, npz_label_key_reads=label_keys, npz_keys_read=npz_keys)
(OUT.parent / 'trace_b1_537.json').write_text(json.dumps(rep, indent=1))
print(json.dumps(dict(result=result, label_file_opens=label_opens, npz_label_key_reads=label_keys), indent=1))

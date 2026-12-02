"""Q3 dynamic check: re-run Step 534 Stage 0 (run.py predict) with outputs redirected to scratch, logging every file
open and every npz member read. Then compare the regenerated FROZEN npz hashes with FREEZE.json. Writes only to
the scratch folder (HERE is patched)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from numpy.lib.npyio import NpzFile

OUT = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
           '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review/stage0_rerun')
REPO = Path('/Users/osegev/Desktop/hallucination_detection')
SRC = REPO / 'results/ssl_corrected_global_score_v1_2026-12-01'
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
shutil.copy(SRC / 'PROTOCOL.md', OUT / 'PROTOCOL.md')

import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location('corrected_global_run', SRC / 'run.py')
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)
LOG.append(('marker', 'import done', ''))
G.HERE = OUT                          # redirect FREEZE.json / FROZEN_*.npz writes to scratch
G.predict()

freeze_old = json.loads((SRC / 'FREEZE.json').read_text())
freeze_new = json.loads((OUT / 'FREEZE.json').read_text())
cmp = {}
for bench in ('processbench', 'prmbench'):
    for side in ('dev', 'test'):
        cmp[f'{bench}_{side}'] = dict(old=freeze_old['benchmarks'][bench]['sides'][side]['sha256'],
                                      new=freeze_new['benchmarks'][bench]['sides'][side]['sha256'])
        a = np.load(SRC / f'FROZEN_{bench}_{side}.npz', allow_pickle=False)
        b = np.load(OUT / f'FROZEN_{bench}_{side}.npz', allow_pickle=False)
        cmp[f'{bench}_{side}']['arrays_equal'] = all(np.array_equal(_orig(a, k), _orig(b, k)) for k in a.files)

LABEL_HINTS = ('gold', 'labels', 'label')
opens = sorted({(p, m) for t, p, m in LOG if t == 'open'})
label_opens = [o for o in opens if any(h in o[0].lower() for h in LABEL_HINTS)]
npz_keys = sorted({(Path(f).name, k) for t, f, k in LOG if t == 'npz'})
label_keys = [x for x in npz_keys if x[1] in ('lab', 'err', 'keep', 'wrong_step', 'y_ans', 'classification')]
report = dict(compare=cmp, n_open_events=len(opens), label_file_opens=label_opens, npz_label_key_reads=label_keys,
              npz_keys_read=npz_keys, all_opens=[o for o in opens if not o[0].startswith(('/Library', '/System', '/usr'))
                                                 and '.venv' not in o[0] and 'site-packages' not in o[0]])
(OUT.parent / 'trace_stage0_534.json').write_text(json.dumps(report, indent=1))
print(json.dumps(dict(compare=cmp, label_file_opens=label_opens, npz_label_key_reads=label_keys), indent=1))

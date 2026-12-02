"""Label-isolation audit for the freeze scripts: records every file opened and every npz key read.

install() must run before any data is loaded. report() lists any correctness field that was read; the scripts assert
that the list is empty.
"""
import os
import sys
from pathlib import Path

FORBIDDEN_KEYS = {'lab', 'err', 'keep', 'gold', 'label', 'labels', 'classification', 'error_steps', 'y'}
FORBIDDEN_NAME_PARTS = ('label', 'gold')
DATA_SUFFIXES = {'.json', '.jsonl', '.npz', '.npy', '.pkl', '.csv', '.tsv', '.parquet', '.txt'}
STATE = dict(opens=[], npz_keys=[], installed=False)


def _hook(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        STATE['opens'].append(os.fsdecode(args[0]))


def install():
    if STATE['installed']:
        return
    sys.addaudithook(_hook)
    import numpy as np
    original = np.lib.npyio.NpzFile.__getitem__

    def getitem(self, key):
        STATE['npz_keys'].append((str(getattr(getattr(self, 'zip', None), 'filename', '?')), str(key)))
        return original(self, key)

    np.lib.npyio.NpzFile.__getitem__ = getitem
    STATE['installed'] = True


def report(root):
    root = str(root)
    opened = sorted({p for p in STATE['opens'] if p.startswith(root) and '/.venv/' not in p})
    label_files = [p for p in opened if Path(p).suffix.lower() in DATA_SUFFIXES
                   and any(part in Path(p).name.lower() for part in FORBIDDEN_NAME_PARTS)]
    label_keys = sorted({(f, k) for f, k in STATE['npz_keys'] if k in FORBIDDEN_KEYS})
    keys = {}
    for f, k in STATE['npz_keys']:
        keys.setdefault(os.path.relpath(f, root) if f.startswith(root) else f, set()).add(k)
    return dict(n_file_opens=len(STATE['opens']), repo_files_opened=[os.path.relpath(p, root) for p in opened],
                npz_keys_read={f: sorted(v) for f, v in sorted(keys.items())},
                label_files_opened=[os.path.relpath(p, root) for p in label_files],
                label_keys_read=[[os.path.relpath(f, root) if f.startswith(root) else f, k] for f, k in label_keys])

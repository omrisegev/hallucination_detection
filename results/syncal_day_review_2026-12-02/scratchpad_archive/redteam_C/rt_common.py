"""Red team C helpers. Loads the experiment's run.py as a module (as stage2.py does) without calling predict/evaluate.
Labels are re-derived with a verbatim copy of stage2.labels (so nothing from the review folder is imported)."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
EXP = ROOT / 'results' / 'ssl_corrected_global_score_v1_2026-12-01'
SCRATCH = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
               '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/redteam_C')


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


G = load('corrected_global_run', EXP / 'run.py')
Pos, L, D, RA, R = G.Pos, G.L, G.D, G.RA, G.R

INPUT = G.DIAG / 'inputs'
GOLD = ROOT / 'results' / 'prm_boost_processbench_v1' / 'local' / 'processbench_gold.json'
PRMB_LABELS = INPUT / 'metadata' / 'prmbench_C_labels.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def labels(bench, side):
    """Verbatim logic of stage2.labels (stage2.py lines 87-101)."""
    split = json.loads(G.FULL_SPLIT.read_text())
    gold = {row['uid']: row for row in json.loads(GOLD.read_text())} if bench == 'processbench' else None
    rows = json.loads(PRMB_LABELS.read_text()) if bench == 'prmbench' else None
    pool = D.load_pool(INPUT, bench, 'C', split, gold, rows)
    part = pool.subset(pool.side == side)
    if bench == 'processbench':
        lab, err, keep, sub = part.lab, part.wrong_step, np.ones(part.off[-1], bool), part.sub
    else:
        err, keep, sub = part.err, part.keep, np.full(part.n, '')
        lab = np.array([int(np.flatnonzero(err[a:b])[0]) if err[a:b].any() else -1
                        for a, b in zip(part.off[:-1], part.off[1:])], dtype=np.int64)
    return SimpleNamespace(bench=bench, n=part.n, uids=part.uids, off=part.off, lab=lab, sub=sub,
                           err=err.astype(bool), keep=keep.astype(bool), group=part.group)


SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')


def pb_f1_indep(pred, lab, sub):
    """Independent PB F1: mean over the 4 subsets of the harmonic mean of error acc (exact first error) and clean acc."""
    f = []
    for s in SUBSETS:
        e = (sub == s) & (lab >= 0)
        c = (sub == s) & (lab < 0)
        ea = 100.0 * np.mean(pred[e] == lab[e])
        ca = 100.0 * np.mean(pred[c] == -1)
        f.append(0.0 if ea + ca == 0 else 2 * ea * ca / (ea + ca))
    return float(np.mean(f))


def first_flag(flags, off):
    pred = np.full(len(off) - 1, -1)
    for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
        idx = np.flatnonzero(flags[a:b])
        if idx.size:
            pred[j] = idx[0]
    return pred


def prmscore_indep(err, flags, keep):
    """Independent PRMScore: positive = valid step (err False), predicted valid = not flagged; kept steps only."""
    y = ~err[keep]
    p = ~flags[keep]
    tp = np.sum(y & p); fp = np.sum(~y & p); tn = np.sum(~y & ~p); fn = np.sum(y & ~p)
    f1p = 2 * tp / (2 * tp + fp + fn)
    f1n = 2 * tn / (2 * tn + fp + fn)
    return float(50 * (f1p + f1n))


def frozen(bench, side):
    with np.load(EXP / f'FROZEN_{bench}_{side}.npz', allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

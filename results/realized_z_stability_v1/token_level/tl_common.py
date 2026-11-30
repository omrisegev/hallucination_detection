"""Loader + candidate builder for the token-level study. Reuses the agent_feature_fix harness (same metrics,
same method of record R0 -> L-SML (pool) -> GAP, same bootstrap). Labels are read only by the evaluation."""
import json, sys, select, socket, selectors, platform  # noqa: F401  (stdlib first: readout_calib/select.py shadows select)
platform.machine()
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'agent_feature_fix'))
from common import SD, L, S, RA, GOLD, first_wrong, strata, sauc, within_auc, CS, RZ, RD  # noqa
import transforms as TR  # noqa
import tl_lib as TL  # noqa

# Data root: env RZ_W, else the PC path, else the cloud upload layout used by agent_feature_fix (calib.W).
# Under W: steps/STEPS_*_C.npz, inputs/{SPLIT.json, prmbench_C_labels.json}, tokens/TOK_*_C.npz (see DATA.md).
import os  # noqa: E402
_CANDS = [os.environ.get('RZ_W'), r'C:/Users/omris/TAU/hd_collection_data/ssl_one_experiment_v1',
          '/mnt/user-data/uploads/hd_collection_data/ssl_one_experiment_v1']
W = next(Path(p) for p in _CANDS if p and Path(p).exists()) if any(p and Path(p).exists() for p in _CANDS) else Path(_CANDS[1])
TOKDIR = W / 'tokens'
FEAT = ('cs', 'rz', 'rd'); COL = {'cs': CS, 'rz': RZ, 'rd': RD}


def load(benches=('processbench', 'prmbench')):
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json')); out = {}
    for bench in benches:
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        F = np.load(W / 'steps' / f'STEPS_{bench}_C.npz'); ne = F['nonempty'].astype(bool); off = F['offsets']
        keep = ne if bench == 'processbench' else np.ones(len(ne), bool)
        full_rows = np.flatnonzero(keep)                        # pool row -> STEPS row
        edges = np.quantile(np.log(np.maximum(C.ntok, 1)), [1 / 3, 2 / 3])
        t = TL.Tok(TOKDIR / f'TOK_{bench}_C.npz'); assert list(t.uids) == list(C.uids)
        side_of_ans = np.array([split[bench][u][1] for u in t.uids])
        for side in ('dev', 'test'):
            am = C.side == side; P = C.subset(am)
            rows = np.concatenate([full_rows[a:b] for a, b, m in zip(C.off[:-1], C.off[1:], am) if m])
            out[bench, side] = dict(P=P, edges=edges, rows=rows, tokmask=t.tok_mask_answers(side_of_ans == side))
        out[bench, 't'] = t
    return out


def variants(t, fit_tok, which):
    """Step arrays (STEPS layout) per feature for the requested token-level variant names.
    fit_tok: boolean token mask of the unlabeled fitting pool (answers of the scored side, or dev for frozen tables)."""
    instep = t.step_of_tok >= 0; fit = fit_tok & instep
    c_pos = TL.cells(t)
    mu_cs = TL.fit_table(t.cs, c_pos, fit)[c_pos]; mu_ex = TL.fit_table(t.ex, c_pos, fit)[c_pos]
    e, lf = TL.tf_feature(t, fit); c_tf = TL.cells(t, tf=True, tf_edges=(e, lf))
    mu_cs_tf = TL.fit_table(t.cs, c_tf, fit)[c_tf]; mu_ex_tf = TL.fit_table(t.ex, c_tf, fit)[c_tf]
    out = {}
    cache = {}

    def drv(val, key, **kw):
        if key not in cache: cache[key] = TL.step_drv(t, val, **kw)[0]
        return cache[key]
    for w in which:
        if w == 'a_pos':
            out[w] = dict(cs=TL.step_top(t, t.cs - mu_cs), rz=TL.step_rz(t, t.ex - mu_ex, despike=False))
        elif w == 'a_pos_despike':
            out[w] = dict(cs=TL.step_top(t, t.cs - mu_cs), rz=TL.step_rz(t, t.ex - mu_ex, despike=True))
        elif w == 'a_tf':
            out[w] = dict(cs=TL.step_top(t, t.cs - mu_cs_tf), rz=TL.step_rz(t, t.ex - mu_ex_tf, despike=False))
        elif w == 'rz_nodespike':        # control: the bank z without the despike and without any null shift
            out[w] = dict(rz=TL.step_rz(t, t.ex, despike=False))
        elif w == 'b_med':
            out[w] = dict(rd=drv(t.cs, 'b_med', init='median'))
        elif w == 'b_skip16':
            out[w] = dict(rd=drv(t.cs, 'b_skip16', warmup=16))
        elif w == 'b_med_step':
            out[w] = dict(rd=drv(t.cs, 'b_med_step', init='median', reset='step'))
        elif w == 'b_rpos':              # rises minus the pool's mean rise at the same token cell (bank EMA)
            _, r = TL.step_drv(t, t.cs); mu_r = TL.fit_table(r, c_pos, fit)[c_pos]
            out[w] = dict(rd=TL.step_top(t, r - mu_r, k=TL.WORST_M))
        elif w.startswith('c_'):         # a_pos + the named b rule applied to the a-corrected cs token series
            b = w[2:]; x = t.cs - mu_cs
            kw = dict(b_med=dict(init='median'), b_skip16=dict(warmup=16), b_med_step=dict(init='median', reset='step'))[b]
            out[w] = dict(cs=TL.step_top(t, x), rz=TL.step_rz(t, t.ex - mu_ex, despike=False), rd=drv(x, 'c' + b, **kw))
        else:
            raise KeyError(w)
    return out


def feat_rows(V, rows):
    return {f: x[rows] for f, x in V.items()}


def build_raw(P, cols, t1=False):
    """raw16 with the variant columns substituted; t1: apply T1 (answer-z then pool median per step position, cap 9)
    to cs, rz, rd after substitution (unchanged features get T1 too, as in T1)."""
    raw = SD.readout(P)
    for f, x in cols.items(): raw[:, COL[f]] = x
    if t1:
        for f in FEAT: raw[:, COL[f]] = TR.pos_center(raw[:, COL[f]], P)
    return raw

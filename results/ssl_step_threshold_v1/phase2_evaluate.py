"""Phase 2: the ONE labelled evaluation of rule C on the ProcessBench test side (pre-declared in PROTOCOL.md).
Reads the phase-1 flags (hash-checked), then the test labels. Run once.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
OUT = Path(__file__).resolve().parent / 'out'
sys.path.insert(0, str(WS / 'agentX1'))
from common import RA, L, D, S, WDIR, GOLD  # noqa: E402

info = json.load(open(OUT / 'PHASE1_INFO.json'))
assert hashlib.sha256(open(OUT / 'PHASE1_TEST_FLAGS.npz', 'rb').read()).hexdigest() == info['phase1_npz_sha256']
P = np.load(OUT / 'PHASE1_TEST_FLAGS.npz')

split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
gold = {g['uid']: g for g in json.load(open(GOLD))}
C = D.load_pool(WDIR, 'processbench', 'C', split, gold, labels)
T = C.subset(C.side == 'test'); assert (T.uids == P['uids']).all()
pi_true = float(T.y_ans.mean())


def evaluate(mask_ans):
    Tm = T.subset(mask_ans) if not mask_ans.all() else T
    rows = L.expand(mask_ans, T.off)
    bd = S.Boot(Tm.group, 2000)
    arms = dict(C=P['flagsC'][rows], no_gate=P['f0'][rows], ref_pihat=P['flags_ref'][rows])
    # context only (uses labels): sC gate at the true pi of this subset
    pt = float(Tm.y_ans.mean())
    arms['ctx_true_pi'] = P['f0'][rows] & L.expand(RA.gate_open(P['sCT'][mask_ans], pt), Tm.off)
    R = {k: RA.score_flags(Tm, v, bd.W, bd.gi) for k, v in arms.items()}
    out = {k: dict(F1=v['F1'], SLA=v['SLA'], err_acc=v['err_acc'], clean_acc=v['clean_acc'],
                   F1_ci=L.ci(v['_boot']['F1']),
                   zero_flag_share=float(np.mean(np.add.reduceat(arms[k].astype(int), Tm.off[:-1]) == 0)))
           for k, v in R.items()}
    for ref in ('ref_pihat', 'no_gate', 'ctx_true_pi'):
        d = R['C']['_boot']['F1'] - R[ref]['_boot']['F1']
        out[f'C_minus_{ref}'] = dict(delta=float(d[0]), ci=L.ci(d))
    out['n_answers'] = int(Tm.n); out['pi_true'] = pt
    return out


half = P['half'].astype(bool)
RES = dict(protocol='PROTOCOL.md', phase1=info, pi_true_test=pi_true,
           full=evaluate(np.ones(T.n, bool)), half_A=evaluate(half), half_B=evaluate(~half))
json.dump(RA.rnd(RES, 4), open(OUT / 'PHASE2_TEST_RESULT.json', 'w'), indent=1)
print(json.dumps(RA.rnd(RES, 3), indent=1))

"""Phase 1 (LABEL-FREE) of the PB test-side confirmation of rule C (agentS2, frozen 2026-11-19).

Rule C: keep a GAP flag only where the global step score sg > tau; an answer with no surviving flag predicts -1.
Everything is fitted on the DEV pool exactly as in agentS2 (method-of-record L-SML step map W, AnswerModel RankGauss +
Wg, sg orientation) and tau = (1 - beta) quantile of sg over GAP-flagged pseudo-clean steps of the dev pseudo-benchmark
(beta = .51, recomputed at full precision from agentS2/out/RULES_processbench.npz). The test side has no synthetic
children, so tau is TRANSFERRED from dev, not re-chosen on test.

Comparator (label-free): sC gate at pi-hat, where sC = dev-fitted answer score on test answers and pi-hat = Jaffe 2015
third moment (agentX3 a1_cont: 17 answer features z-scored on the TEST pool). No gate is the other reference.

This file never reads Cd.lab / err / y_ans / wrong_step / clean_step / keep / cls of the test side.
Run:  cd $WS && HD_ROOT=$WS/hd python <this file>
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
OUT = Path(__file__).resolve().parent / 'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(WS / 'agentX1')); sys.path.insert(0, str(WS / 'agentX3'))
from common import load_dev, RA, L, D, WDIR, GOLD, ONE  # noqa: E402
import est_lib as E  # noqa: E402

BETA = 0.51
B = load_dev('processbench', draws=10)
Cd, f0, s0, sgC, AM = B['Cd'], B['f0'], B['s0'], B['sgC'], B['AM']
W = np.asarray(B['ev0']['W'])
sg_sign = 1. if np.corrcoef(sgC, s0)[0, 1] >= 0 else -1.

# ---- tau at full precision from the frozen dev pseudo-benchmark
z = np.load(WS / 'agentS2/out/RULES_processbench.npz', allow_pickle=True)
kerr, plen, pf, psg = z['pseudo_kerr'], z['pseudo_len'], z['pseudo_flags'].astype(bool), z['pseudo_sg']
npair = int((kerr < 0).sum()); assert (kerr[:npair] < 0).all() and (kerr[npair:] >= 0).all()
nclean_steps = int(plen[:npair].sum())
refv = psg[:nclean_steps][pf[:nclean_steps]]
tau = float(np.quantile(refv, 1 - BETA))
assert abs(tau - 1.40236) < 1e-5, tau
# dev reproduction of the frozen flags (validates the transfer code path on dev)
assert ((f0 & (sg_sign * sgC > tau)) == z['flagsC'].astype(bool)).all()
assert np.allclose(L.r0_cols(B['rawC'], Cd.act, Cd.off) @ W, s0, atol=1e-9)
assert np.allclose(sg_sign * (AM.rg(B['rawC'], Cd.act) @ AM.Wg), sg_sign * sgC, atol=1e-9)

# ---- test side, dev-fitted maps
split = json.load(open(WDIR / 'inputs' / 'SPLIT.json'))
labels = json.load(open(WDIR / 'inputs' / 'prmbench_C_labels.json'))
gold = {g['uid']: g for g in json.load(open(GOLD))}
C = D.load_pool(WDIR, 'processbench', 'C', split, gold, labels)
T = C.subset(C.side == 'test'); assert set(T.side) == {'test'}
rawT = D.readout(T)
s0T = L.r0_cols(rawT, T.act, T.off) @ W
f0T = L.gap_flags(s0T, T.off)
sgT = sg_sign * (AM.rg(rawT, T.act) @ AM.Wg)
flagsC = f0T & (sgT > tau)
FT = RA.feats(AM, T, rawT, ONE)[0]
sCT = AM.score(FT)
pihat = float(E.tensor_prevalence(E.zscore(FT))['pi'])
open_pihat = RA.gate_open(sCT, pihat)
flags_ref = f0T & L.expand(open_pihat, T.off)
half = RA.halves(T.group, 'testhalf')

np.savez_compressed(OUT / 'PHASE1_TEST_FLAGS.npz', uids=T.uids, flagsC=flagsC, f0=f0T, flags_ref=flags_ref,
                    open_pihat=open_pihat, sCT=sCT, sgT=sgT, s0T=s0T, half=half)
h = hashlib.sha256(open(OUT / 'PHASE1_TEST_FLAGS.npz', 'rb').read()).hexdigest()
zero = np.add.reduceat(flagsC.astype(int), T.off[:-1]) == 0
info = dict(tau=tau, beta=BETA, sg_sign=sg_sign, n_test_answers=int(T.n), n_test_groups=int(len(np.unique(T.group))),
            n_test_steps=int(T.off[-1]), pihat_test=pihat, zero_flag_share_C=float(zero.mean()),
            flag_keep_share_C=float(flagsC.sum() / f0T.sum()), half_A_answers=int(half.sum()),
            phase1_npz_sha256=h)
json.dump(info, open(OUT / 'PHASE1_INFO.json', 'w'), indent=1)
print(json.dumps(info, indent=1))

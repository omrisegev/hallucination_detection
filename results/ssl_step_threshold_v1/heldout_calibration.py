"""Does rule C still work when tau is learned on synthetic pairs built from SOME dev answers and evaluated only on
the OTHER dev answers? (descriptive, 2026-11-21)

Each draw: split the dev question groups at random 50/50 into a calibration half and an evaluation half. Draw m pseudo
pairs only from parents in the calibration half (V4 donors come from the same question, so a group split also keeps
donor steps out of the evaluation half). Choose beta / tau on those pairs exactly as rule C. Apply tau to the evaluation
half only, and compare on the SAME answers with the label-free reference (PB: answer-score gate at pi-hat .580;
PRMBench: no gate). The head-1 maps (L-SML, RankGauss, Wg) are still the dev-pool fits, as in rule C; only the
threshold calibration is separated. 200 draws per size.
"""
import json, sys, time
from pathlib import Path

import numpy as np

WS = Path('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/d15d4489-a581-4d83-8971-0b5a5692d733/scratchpad/ssl_ws')
HERE = Path(__file__).resolve().parent; OUT = HERE / 'out'
sys.path.insert(0, str(WS / 'agentX1')); sys.path.insert(0, str(HERE))
from common import load_dev, RA, L  # noqa: E402
from size_curve import pseudo_tables, select_tau  # noqa: E402

REPS, SEED = 200, 20261121
PIHAT = {'processbench': .580, 'prmbench': .704}
TAU_C = {'processbench': 1.4023637527655426, 'prmbench': 2.035306788637433}


def main():
    t0 = time.time(); RES = {}
    for bench in ('processbench', 'prmbench'):
        key = 'F1' if bench == 'processbench' else 'PRMScore'
        B = load_dev(bench, draws=10); Cd, f0, sC = B['Cd'], B['f0'], B['sC']
        sg = B['sgC'] * (1. if np.corrcoef(B['sgC'], B['s0'])[0, 1] >= 0 else -1.)
        z = np.load(WS / f'agentS2/out/RULES_{bench}.npz', allow_pickle=True); T = pseudo_tables(z)
        grp_of = dict(zip(Cd.uids, Cd.group))
        pair_grp = np.array([grp_of[u] for u in z['pseudo_parent'][:T['npair']]])
        groups = np.unique(Cd.group); rng = np.random.default_rng(SEED)
        sizes = [25, 50, 100, 200, 400, 800] + ([1600, 3200] if bench == 'prmbench' else []) + ['all_in_half']
        rows = {}
        for m in sizes:
            vals = dict(C=[], ref=[], C_frozen=[], true_pi=[], tau=[], n_eval=[], n_pairs=[])
            for r in range(REPS):
                cal = set(rng.choice(groups, len(groups) // 2, replace=False))
                pool = np.flatnonzero(np.isin(pair_grp, list(cal)))
                idx = pool if m == 'all_in_half' or m >= len(pool) else rng.choice(pool, m, replace=False)
                b, tau = select_tau(bench, T, idx)
                ev = ~np.isin(Cd.group, list(cal)); E = Cd.subset(ev); rows_ev = L.expand(ev, Cd.off)
                fE, sgE, sCE = f0[rows_ev], sg[rows_ev], sC[ev]
                if bench == 'processbench':
                    ref = fE & L.expand(RA.gate_open(sCE, PIHAT[bench]), E.off)
                else:
                    ref = fE
                tp = fE & L.expand(RA.gate_open(sCE, float(E.y_ans.mean())), E.off)   # context (labels)
                vals['C'].append(RA.score_flags(E, fE & (sgE > tau))[key]); vals['ref'].append(RA.score_flags(E, ref)[key])
                vals['C_frozen'].append(RA.score_flags(E, fE & (sgE > TAU_C[bench]))[key])
                vals['true_pi'].append(RA.score_flags(E, tp)[key])
                vals['tau'].append(tau); vals['n_eval'].append(int(E.n)); vals['n_pairs'].append(int(len(idx)))
            v = {k: np.array(x, float) for k, x in vals.items()}; d = v['C'] - v['ref']
            q = lambda x: [float(np.percentile(x, p)) for p in (5, 50, 95)]
            rows[str(m)] = dict(n_pairs_median=float(np.median(v['n_pairs'])), n_eval_median=float(np.median(v['n_eval'])),
                                tau_q=q(v['tau']), C_q=q(v['C']), ref_q=q(v['ref']), diff_q=q(d),
                                share_C_beats_ref=float(np.mean(d > 0)),
                                diff_vs_true_pi_q=q(v['C'] - v['true_pi']),
                                diff_vs_frozen_tau_q=q(v['C'] - v['C_frozen']))
            print(bench, m, json.dumps(RA.rnd(rows[str(m)], 3)), f'{time.time() - t0:.0f}s', flush=True)
        RES[bench] = dict(reference=('answer-score gate at pi-hat .580' if bench == 'processbench' else 'no gate'), rows=rows)
    json.dump(RA.rnd(RES, 4), open(OUT / 'HELDOUT_CALIBRATION.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

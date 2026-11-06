"""Labelled decomposition (diagnostic, not a candidate): does GV's loss come from the ranking or from the count?
  rankGV_kC10: GV ranking with C10's k;   rankC10_kGV: C10 ranking with GV's k.  python decompose.py -> DECOMPOSE.json"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import run as G
E, S8, W, M = G.E, G.S8, G.W, G.M
out = {}
for b, rep in (('prmbench', 'R1'), ('prmbench', 'R0'), ('socratic', 'R0')):
    for p in M.PRMS:
        c, ans_eval, X, ab, wk = W.load(b, p, rep); off = c.off
        st = lambda s, F: (np.where(ans_eval, E.per_answer_auc(c.err, s, off, wk), np.nan), E.counts_by_answer(c, F) * ans_eval[:, None])
        r10, rg = G.method(c, X, ab, 'C10'), G.method(c, X, ab, 'GV')
        k10 = np.rint(np.add.reduceat(r10['P'], off[:-1])).astype(int); kg = np.rint(np.add.reduceat(rg['P'], off[:-1])).astype(int)
        cells = {'C10': (r10['rank'], k10), 'GV': (rg['rank'], kg), 'rankGV_kC10': (rg['rank'], k10), 'rankC10_kGV': (r10['rank'], kg)}
        Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
        S = {a: st(s, E.topk_flags(s, off, k)) for a, (s, k) in cells.items()}
        o = {a: S8.point(c, S[a])['gap_prmscore'] for a in cells}
        o.update({f'{a}_minus_C10': S8.boot(c, S[a], S['C10'], Wa)['official'] for a in ('GV', 'rankGV_kC10', 'rankC10_kGV')})
        o['mean_k_C10'], o['mean_k_GV'] = float(k10[ans_eval].mean()), float(kg[ans_eval].mean())
        out[f'{b}|{p}|{rep}'] = o
        print(b, p, rep, ' '.join(f"{a} {o[a + '_minus_C10']['delta']:+.2f}" for a in ('GV', 'rankGV_kC10', 'rankC10_kGV')), f"k {o['mean_k_C10']:.2f}->{o['mean_k_GV']:.2f}", flush=True)
(HERE / 'DECOMPOSE.json').write_text(json.dumps(out, indent=1, default=float))

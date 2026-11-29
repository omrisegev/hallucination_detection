"""PB avg F1 for base vs T1/T1b under two DIAGNOSTIC answer gates (no gate gives F1 = 0 in every arm).
oracle: clean answers closed by their gold label (upper bound). true-pi: open the top pi_true share of answers by the
answer score max_step(fused s) (pi from gold, diagnostic). Paired clustered bootstrap vs base. Test and dev."""
from common import *
import final_eval as FE
out = {}
Pdev, _ = FE.D['processbench', 'C', 'dev']
for side in ('dev', 'test'):
    P, e = FE.D['processbench', 'C', side]; bt = S.Boot(P.group)
    C = FE.candidates(P, Pdev if side == 'test' else None); C = {k: C[k] for k in C if k in ('base', 'T1_poscenter_3', 'T1b_poscenter_3_devtable')}
    pi = float(np.mean(P.lab >= 0)); res = {}
    for nm, cols in C.items():
        raw = FE.raw_for(P, nm, cols); ev, s, f, _ = S.step_eval(P, raw); pred = L.pb_predict(f, P.off)
        amax = np.maximum.reduceat(s, P.off[:-1]); thr = np.quantile(amax, 1 - pi)
        gates = {'none': pred, 'oracle': np.where(P.lab >= 0, pred, -1), 'true_pi': np.where(amax >= thr, pred, -1)}
        res[nm] = {g: RA.pb_boot(P, p, bt.W, bt.gi) for g, p in gates.items()}
    cell = {}
    for nm in res:
        for g in res[nm]:
            for m in ('F1', 'SLA'):
                d = res[nm][g][m] - res['base'][g][m]
                cell[f'{nm}/{g}/{m}'] = dict(point=float(res[nm][g][m][0]), delta=float(d[0]), ci=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])
    out[side] = dict(pi_true=pi, cells=cell)
    for k, v in cell.items(): print(side, k, round(v['point'], 2), round(v['delta'], 2), [round(x, 2) for x in v['ci']], flush=True)
json.dump(out, open(Path(__file__).parent / 'PB_F1_GATES.json', 'w'), indent=1)

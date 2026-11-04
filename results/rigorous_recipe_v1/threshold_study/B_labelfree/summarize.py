"""Collect cells/*.json into SUMMARY.json and print the per-cell tables.  python summarize.py"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = [('prmbench', p, 'R1') for p in ('qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm')] + \
        [('socratic', p, 'R0') for p in ('qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm')]
ARMS = ['C10_0', 'FPQ_A@0.05', 'FPQ_A@0.5', 'FPQ_G@0.05', 'FPQ_G@0.5', 'FPA@0.05', 'FPA@0.5', 'YJ_A@gap', 'YJ_G@gap',
        'GMM_A', 'GMMT_A', 'GMMT_G', 'OTSU_A', 'VALLEY_G', 'GAPNC', 'GAPSIG', 'GAPSIG_N']


def band(grid, tol=.015):
    """Grid rates r with |prev(r) - r| < tol: the quasi-fixed set of the rate -> prevalence map."""
    return [float(r) for r, p in grid.items() if abs(p - float(r)) < tol]


def main():
    S = {}
    for b, p, rep in ORDER:
        f = HERE / 'cells' / f'{b}_{p}_{rep}.json'
        if not f.exists():
            continue
        R = json.loads(f.read_text()); key = f'{b}|{p}'; t = R['_label']['true_prev']
        rows = {}
        for a in ARMS:
            if a not in R:
                continue
            o = R[a]
            rows[a] = dict(prev=o['prev'], grp_rate=o['grp_rate'], mem_rate=o['mem_rate'], prmscore=o['prmscore'],
                           d=o.get('minus_C10', {}).get('delta', 0.), ci=o.get('minus_C10', {}).get('ci', [0, 0]),
                           wauc_rank=o['wauc_rank'], wauc_P=o['wauc_P'], fl_err=o['fl_err'], mae_k=o['mae_k'],
                           grp_J=o['grp_J_mean'], mem_J=o['mem_J_mean'])
        diag = {}
        for k in ('FPQ_A', 'FPQ_G', 'FPA'):
            runs = [R[a] for a in R if a.startswith(k + '@')]
            if runs:
                diag[k] = dict(slope=runs[0]['slope'], band=band(runs[0]['grid']),
                               finals=[round(o['fixed_point']['final_rate'], 3) for o in runs])
        for k in ('YJ_A', 'YJ_G'):
            runs = [R[a] for a in R if a.startswith(k + '@')]
            if runs:
                diag[k] = dict(prev=[round(o['prev'], 3) for o in runs], converged=[o['em']['converged'] for o in runs],
                               iters=[o['em']['iters'] for o in runs])
        for k in ('GMM_A', 'GMMT_A', 'GMM_G', 'GMMT_G'):
            if k in R:
                pc = R[k]['per_channel_fit']
                diag[k] = dict(start_disagree=sum(max(v['starts_w_hi']) - min(v['starts_w_hi']) > .05 for v in pc.values()),
                               n=len(pc), w_hi=[round(v['w_hi'], 3) for v in pc.values()],
                               tau_prev={tt: round(v['prev'], 3) for tt, v in R[k]['tau_curve'].items()})
        for k in ('GAPSIG', 'GAPSIG_N'):
            if k in R:
                diag[k] = {a: (round(v['prev'], 3), round(v['grp_rate'], 3), round(v['prmscore'], 2)) for a, v in R[k]['alpha_curve'].items()}
        S[key] = dict(true_prev=t, rows=rows, diag=diag)
        print(f'\n== {key} true {t:.3f}')
        print(f"  {'arm':12s} {'prev':>6s} {'grpR':>6s} {'PRMS':>6s} {'d':>6s} {'ci':>15s} {'wAUC':>6s} {'wAUC_P':>6s} {'fl/err':>6s} {'mae':>5s} {'grpJ':>5s}")
        for a, r in rows.items():
            print(f"  {a:12s} {r['prev']:6.3f} {r['grp_rate']:6.3f} {r['prmscore']:6.2f} {r['d']:+6.2f} {str(np.round(r['ci'], 2)):>15s}"
                  f" {r['wauc_rank']:6.3f} {r['wauc_P']:6.3f} {r['fl_err']:6.2f} {r['mae_k']:5.2f} {r['grp_J']:5.3f}")
        for k, v in diag.items():
            print(f'  {k}: {v}')
    (HERE / 'SUMMARY.json').write_text(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()

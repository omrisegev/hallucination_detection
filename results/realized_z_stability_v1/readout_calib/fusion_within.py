"""Real-benchmark test of the WITHIN_SELECTION.json choices (A per channel, B joint fused) vs Top10.
Method of record pipeline (R0, L-SML on the pool, GAP); paired clustered bootstrap as fusion.py. Also the fused score's
within-answer AUC (first gold error vs all other steps of the answer)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1'))
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA  # noqa: E402
from calib import W, GOLD, CANDS, first_wrong  # noqa: E402
from calib_within import within_auc  # noqa: E402
SEL = json.load(open(HERE / 'WITHIN_SELECTION.json'))
OUT = 'FUSION_WITHIN.json'
ARMS = {'top10': ['top10'] * 11, 'A_per_channel': SEL['A']['choice'], 'B_joint_fused': SEL['B']['choice']}


def raw_with(P, choice):
    raw = SD.readout(P)
    for c, r in enumerate(choice):
        if r != 'top10': raw[:, c] = SD.candidate(P, c, r)
    return raw


def main():
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json')); out = {}
    for bench in ('prmbench', 'processbench'):
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        for side in ('dev', 'test'):
            P = C.subset(C.side == side); bt = S.Boot(P.group); res = {}; wa = {}
            fw = first_wrong(P)
            for arm, ch in ARMS.items():
                ev, s, f, X = S.step_eval(P, raw_with(P, ch))
                res[arm] = RA.score_flags(P, f, bt.W, bt.gi); wa[arm] = within_auc(s, P.off, fw)
            row = {}
            for arm, r in res.items():
                for m in (['PRMScore'] if bench == 'prmbench' else ['SLA', 'F1']):
                    d = r['_boot'][m] - res['top10']['_boot'][m]
                    row[f'{arm}/{m}'] = dict(point=float(r['_boot'][m][0]), delta=float(d[0]), ci=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])
                row[f'{arm}/fused_within_auc'] = wa[arm]
            out[f'{bench}/{side}'] = row
            print(bench, side, {k: (round(v['point'], 2), round(v['delta'], 2), [round(x, 2) for x in v['ci']]) if isinstance(v, dict) else round(v, 4) for k, v in row.items()}, flush=True)
    json.dump(out, open(HERE / OUT, 'w'), indent=1)


if __name__ == '__main__':
    main()

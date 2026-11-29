"""Method of record (R0, L-SML fit on the pool itself, GAP) with the readouts frozen in SELECTION.json.
Arms: top10 (method of record), global rule, per-channel rule. PRMBench PRMScore; PB macro SLA and avg F1.
Paired clustered bootstrap (corrected question groups, 2000 draws, as run_analysis.py). CPU."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'results/ssl_one_experiment_v1'))
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA  # noqa: E402
from calib import W, GOLD  # noqa: E402

SEL = json.load(open(HERE / 'SELECTION.json')); CANDS = json.load(open(HERE / 'CALIB.json'))['cands']


def raw_with(P, rule):
    raw = SD.readout(P)                        # top10 + step5
    if rule == 'top10': return raw
    for c, t in enumerate(SEL['per_channel_choice']):
        r = SEL['global_choice'] if rule == 'global' else SEL['per_channel_choice'][t]
        raw[:, c] = SD.candidate(P, c, r)
    return raw


def main():
    split = json.load(open(W / 'inputs/SPLIT.json')); gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W / 'inputs/prmbench_C_labels.json')); out = {}
    for bench in ('prmbench', 'processbench'):
        C = SD.load_pool(W, bench, 'C', split, gold, labels)
        for side in ('dev', 'test'):
            P = C.subset(C.side == side); bt = S.Boot(P.group); res = {}
            for rule in ('top10', 'global', 'per_channel'):
                ev, s, f, X = S.step_eval(P, raw_with(P, rule))
                res[rule] = RA.score_flags(P, f, bt.W, bt.gi)
            key = 'PRMScore' if bench == 'prmbench' else 'SLA'
            row = {}
            for rule, r in res.items():
                for m in ([key] if bench == 'prmbench' else ['SLA', 'F1']):
                    d = r['_boot'][m] - res['top10']['_boot'][m]
                    row[f'{rule}/{m}'] = dict(point=float(r['_boot'][m][0]), delta=float(d[0]), ci=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])
            out[f'{bench}/{side}'] = row
            print(bench, side, {k: (round(v['point'], 2), round(v['delta'], 2), [round(x, 2) for x in v['ci']]) for k, v in row.items()}, flush=True)
    json.dump(out, open(HERE / 'FUSION.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

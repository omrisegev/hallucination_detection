"""Every SynCal version of 2026-12-02 scored through Step 534's own Stage 2 code path (descriptive, no new arm).

Reads the frozen predictions FROZEN_<bench>_<side>.npz of results/ssl_corrected_global_score_v1_2026-12-01 and the
labels through that folder's stage2.labels(). Re-derives the arm metrics and checks them against RESULT_DEV.json and
RESULT_TEST.json, then adds the one contrast Step 534 did not report: corrected global score + change point minus
frozen SynCal. That contrast is a post-hoc summary of predictions already scored once on 2026-12-02; it chooses
nothing. Writes VERSIONS.json next to this file.

Run:  .venv/bin/python -B results/syncal_day_review_2026-12-02/versions.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
STEP534 = ROOT / 'results' / 'ssl_corrected_global_score_v1_2026-12-01'
spec = importlib.util.spec_from_file_location('step534_stage2', STEP534 / 'stage2.py')
S2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S2)

ARMS = ('syncal_frozen', 'syncal_change_point', 'corrected_global', 'corrected_global_change_point',
        'corrected_global_mean')
CONTRASTS = (('corrected_global_change_point', 'syncal_frozen'),      # new, descriptive
             ('corrected_global', 'syncal_frozen'),                   # Step 534 primary (parity)
             ('syncal_change_point', 'syncal_frozen'),                # parity
             ('corrected_global_change_point', 'corrected_global'),   # parity
             ('corrected_global', 'corrected_global_mean'),           # parity
             ('corrected_global_mean', 'syncal_frozen'))              # new, descriptive (control vs SynCal)
REPORTED = {'dev': json.loads((STEP534 / 'RESULT_DEV.json').read_text()),
            'test': json.loads((STEP534 / 'RESULT_TEST.json').read_text())}


def main():
    out = {'scope': 'descriptive re-read of Step 534 frozen predictions; dev and test sides already scored on 2026-12-02',
           'source': str(STEP534.relative_to(ROOT)), 'cells': {}}
    for bench in ('processbench', 'prmbench'):
        for side in ('dev', 'test'):
            s = S2.Side(bench, side, {'thresholds': {}})
            metric = s.metric
            cell = {'n_answers': int(s.data.n), 'n_groups': int(len(np.unique(s.data.group))), 'arms': {}, 'contrasts': {}}
            rep = REPORTED[side]['benchmarks'][bench]
            for arm in ARMS:
                a = s.arm(arm)
                want = rep['arms'][arm][metric]
                assert abs(a[metric] - want) < 1e-9, (bench, side, arm, a[metric], want)
                row = {metric: a[metric], f'{metric}_ci': a[f'{metric}_ci']}
                if bench == 'processbench':
                    pred = s.preds[arm]
                    error = s.data.lab >= 0
                    row.update(exact=a['exact'], clean=a['clean'], opened=a['opened'], err_acc=a['err_acc'],
                               clean_acc=a['clean_acc'], first_flag_step0=int((pred == 0).sum()),
                               hits_step0=int((error & (pred == 0) & (s.data.lab == 0)).sum()),
                               per_subset={k: round(v['F1'], 4) for k, v in a['per_subset'].items()})
                else:
                    # email convention (fig3): TPR = correct steps kept, FPR = erroneous steps passed as correct
                    row.update(TPR_correct_kept=100 - a['FPR_err'], FPR_error_passed=100 - a['TPR_err'],
                               flag_rate=a['flag_rate'], pi_step=a['pi_step'])
                cell['arms'][arm] = row
            for a_name, b_name in CONTRASTS:
                d = s.scores[a_name]['_boot'][metric] - s.scores[b_name]['_boot'][metric]
                c = {'delta': float(d[0]), 'ci': S2.L.ci(d), 'share_le_0': float(np.mean(d[1:] <= 0))}
                if bench == 'prmbench':
                    c['share_le_margin_-0.50'] = float(np.mean(d[1:] <= -0.50))
                key = f'{a_name}_vs_{b_name}'
                if key in rep['deltas']:
                    assert abs(c['delta'] - rep['deltas'][key]['delta']) < 1e-9, key
                    assert np.allclose(c['ci'], rep['deltas'][key]['ci'], atol=1e-9), key
                    c['parity'] = 'matches Step 534 RESULT file'
                else:
                    c['parity'] = 'new descriptive contrast'
                cell['contrasts'][key] = c
            out['cells'][f'{bench}_{side}'] = cell
            print(f'== {bench} {side}: {cell["n_answers"]} answers, {cell["n_groups"]} groups')
            for arm in ARMS:
                print(f'  {arm:32s} {cell["arms"][arm][metric]:.2f}  CI {np.round(cell["arms"][arm][metric + "_ci"], 2)}')
            for key, c in cell['contrasts'].items():
                extra = f'  share<=-0.5 {c["share_le_margin_-0.50"]:.4f}' if bench == 'prmbench' else ''
                print(f'  {key:60s} {c["delta"]:+.2f} [{c["ci"][0]:+.2f}, {c["ci"][1]:+.2f}]  share<=0 {c["share_le_0"]:.4f}'
                      f'{extra}  ({c["parity"]})')
    (HERE / 'VERSIONS.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()

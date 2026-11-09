"""TABLES.md from RESULTS.json (python run.py tables)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OFF = {'prmbench': 'PRMScore', 'socratic': 'PRMScore', 'hard2verify': 'Balanced F1'}
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
ARMS = ['R1', 'V1', 'V2', 'V1V2', 'V1g']
LABEL = {'R1': 'R1 = C4.U (frozen)', 'V1': 'V1 PRM once, raw p', 'V2': 'V2 raw telemetry', 'V1V2': 'V1+V2',
         'V1g': 'V1g (diagnostic: V1, GAP vote on p)'}


def ci(b, m):
    x = b[m]
    return f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]" if m == 'official' else \
        f"{x['delta']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"


def main():
    R = json.loads((HERE / 'RESULTS.json').read_text())['cells']
    L = ['# GSP input variants on frozen C4.U (development data)', '',
         'Source: `RESULTS.json` (this dir), produced by `run.py`; parity in `PARITY.json`.',
         'All variants call `frozen_c4u/c4u.py:c4u` unchanged; only the input columns and the absolute-vote map differ.',
         'Counts (flags, errors, no-flag share, step error rate) are over the steps the benchmark labels, on the evaluated answers.',
         'CIs: paired bootstrap of (variant - R1), 2000 draws over source groups, fits held fixed (`E.boot_weights`).', '',
         '## What each arm is', '',
         '- **R1** = frozen C4.U: [zp (answer-z of the PRM risk arm), p standardized over the cell, 16 channels as answer-z of the '
         'global rank->normal]; col 0 GAP vote, col 1 votes p > .5. Parity with `c4u_external_v1/FIXED.json` C4.U: 12/12 cells, '
         'PRMScore / within-AUC / prevalence diff < 1e-9, flag hash equal (`PARITY.json`, 180 checks, max diff 1.4e-14).',
         '- **V1** (gsp-v1-prm-raw-once): zp dropped; the PRM enters once as p = 1 - reward, standardized over the cell (one affine '
         'map for all steps, so no within-answer normalization). It is column 0 (the L-SML anchor, never re-oriented) and votes '
         'p > .5. Reason: p > .5 is the recipe\'s own rule for the raw PRM column; the GAP vote is a within-answer rule, which is '
         'what V1 removes. Telemetry as R1.',
         '- **V1g** (diagnostic only): V1 with the GAP vote on column 0, to separate the vote choice from the input change.',
         '- **V2** (gsp-v2-tele-raw): the 16 channels enter as raw values with one global standardization per channel over the cell '
         '(affine; digit channels over their active steps, inactive steps set to 0, the same neutral fill R1 uses; 45-315 inactive '
         'steps on PRMBench, 0 on Socratic/Hard2Verify; no non-finite values). No rank->normal, no answer-z. PRM columns as R1.',
         '- **V1+V2**: both.',
         '- Votes everywhere follow the frozen code: GAP votes on telemetry after orientation; the GAP rule z-scores within the '
         'answer internally, so the vote itself is unchanged by any per-answer affine map; V2 changes the votes only through '
         'dropping the rank->normal map.',
         '- Earlier, different tests: stage-1 R2 centered within answer + one global SD (not raw); R3 one PRM view but a '
         'centered logit (still within-answer); Step 493 (`results/raw17_only_v1`) used raw logit PRM plus rank->normal channels '
         'with global top-B votes and the old count. V1 here keeps everything of C4.U and drops only zp; V2 drops the '
         'rank->normal as well as answer-z.',
         '- PRM+GAP picks the better of two PRM scales with labels on the evaluated answers (as in FIXED.json). '
         'Oct 22 fusion = stored CHAIN_N16 + GAP (PRMBench only; `email_2026-11-08/NUMBERS.json`).',
         '- No RecipeFailure in any of 60 fits. Label switches without failure: V1 on PRMBench Qwen-72B (prevalence .774, '
         'within-AUC .174) and the frozen R1 itself on Hard2Verify RLHFlow (prevalence .850); V2 keeps that switch (.793).', '']
    for bench in ('prmbench', 'socratic', 'hard2verify'):
        keys = [f'{bench}|{p}' for p in PRMS if f'{bench}|{p}' in R]
        if not keys:
            continue
        L += [f'## {bench} ({OFF[bench]})', '']
        L += ['| arm | PRM | official, own count | minus R1 | official, GAP count | minus R1 (GAP) | within-AUC | minus R1 | '
              'mean flags / true errors | no-flag share / error-free share | est. prevalence / true step error rate | groups | group holding column 0 |',
              '|' + '---|' * 13]
        for arm in ARMS:
            for k in keys:
                a = R[k]['arms'][arm]; prm = k.split('|')[1]
                if 'failure' in a:
                    L.append(f'| {LABEL[arm]} | {prm} | RecipeFailure: {a["failure"]} |' + ' |' * 11); continue
                o, g = a['own'], a['gap']
                b = R[k]['boot'].get(f'{arm}.own - R1.own'); bg = R[k]['boot'].get(f'{arm}.gap - R1.gap')
                L.append(f"| {LABEL[arm]} | {prm} | {o['official']:.2f} | {ci(b, 'official') if b else '-'} | {g['official']:.2f} | "
                         f"{ci(bg, 'official') if bg else '-'} | {o['within_auc']:.4f} | {ci(b, 'auc') if b else '-'} | "
                         f"{o['mean_flags']:.2f} / {o['mean_true_errors']:.2f} | {o['no_flag_share']:.3f} / {o['true_error_free_share']:.3f} | "
                         f"{o['est_prevalence']:.3f} / {o['true_step_error_rate']:.3f} | {a['K']} | {', '.join(a['anchor_group_members'])} |")
        L += ['', 'Reference rows (not refitted here; FIXED.json / NUMBERS.json):', '',
              '| row | PRM | official | within-AUC | mean flags / true errors | no-flag share / error-free share |', '|---|---|---|---|---|---|']
        for k in keys:
            prm = k.split('|')[1]
            for m, r in R[k]['references'].items():
                cm = f"{r['mean_flags']:.2f} / {r['mean_true_errors']:.2f} | {r['no_flag_share']:.3f} / {r['true_error_free_share']:.3f}" \
                    if 'mean_flags' in r else '- | -'
                L.append(f"| {m} | {prm} | {r['official']:.2f} | {r['within_auc']:.4f} | {cm} |")
        L += ['', 'Each arm minus PRM+GAP (official, own count; paired bootstrap, fits fixed):', '',
              '| arm | ' + ' | '.join(k.split('|')[1] for k in keys) + ' |', '|---|' + '---|' * len(keys)]
        for arm in ARMS:
            cells = []
            for k in keys:
                b = R[k]['boot'].get(f'{arm}.own - PRM+GAP')
                cells.append(ci(b, 'official') if b else 'fail')
            L.append(f'| {LABEL[arm]} | ' + ' | '.join(cells) + ' |')
        L.append('')
    L += ['## Groups per arm (column names; first listed group order as fitted)', '']
    for k, v in R.items():
        for arm in ARMS:
            a = v['arms'][arm]
            if 'failure' in a:
                continue
            L.append(f"- {k} {arm}: K={a['K']}, unassigned {a['unassigned']}; " +
                     '; '.join('{' + ', '.join(g) + '}' for g in a['groups']))
    (HERE / 'TABLES.md').write_text('\n'.join(L) + '\n')
    print('TABLES.md written')


if __name__ == '__main__':
    main()

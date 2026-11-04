"""Stability of the LABELLED per-channel Youden threshold (ATLAS.json) -> STABILITY.json + printed tables.
Units: t_sd = threshold / pooled SD of the channel in that cell (scale-free); q = pooled quantile of the threshold.
python analyze.py"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
A = json.loads((HERE / 'ATLAS.json').read_text())
PRMS = ['qwen_prm_7b', 'qwen_prm_72b', 'pure_prm', 'rlhflow_prm']
REPS = [('prmbench', 'R1'), ('prmbench', 'R0'), ('prmbench', 'G'), ('prmbench', 'RAW'), ('socratic', 'R0')]
out = {}


def chans(b, r):
    return list(A[f'{b}|{PRMS[0]}|{r}'].keys())


# 1) across the 4 PRM cells (same benchmark, same representation)
print('== across-PRM spread of the Youden threshold (SD over 4 PRMs); per channel: J min, q SD, t_sd SD, label-sign agreement')
for b, r in REPS:
    rows = {}
    for ch in chans(b, r):
        d = [A[f'{b}|{p}|{r}'][ch] for p in PRMS]
        q = np.array([x['youden_q'] for x in d]); t = np.array([x['youden_t_sd'] for x in d]); J = np.array([x['J'] for x in d])
        rows[ch] = dict(q=q.round(3).tolist(), t_sd=t.round(3).tolist(), J=J.round(3).tolist(), q_sd=float(q.std()), t_sd_sd=float(t.std()),
                        J_min=float(J.min()), same_label_sign=len({x['label_sign'] for x in d}) == 1,
                        auc_within=[round(x['auc_within'], 3) for x in d], auc_pooled=[round(x['auc_pooled'], 3) for x in d],
                        bimodal=[x['bimodal'] for x in d], ovl=[round(x['ovl'], 3) for x in d],
                        err_above=[round(x['err_above'], 3) for x in d], flag_rate=[round(x['flag_rate'], 3) for x in d],
                        c10_sign_agree=[x['sign_agree'] for x in d])
    out[f'acrossPRM|{b}|{r}'] = rows
    qs = np.array([v['q_sd'] for v in rows.values()]); ts = np.array([v['t_sd_sd'] for v in rows.values()])
    print(f'{b:8s} {r:3s}: median over {len(rows)} channels  q SD {np.median(qs):.3f}  t_sd SD {np.median(ts):.3f}  '
          f'(telemetry only: q SD {np.median(qs[2 if r in ("R1", "R0") else 1:]):.3f}, t_sd SD {np.median(ts[2 if r in ("R1", "R0") else 1:]):.3f})')
    for ch, v in rows.items():
        print(f'    {ch:30s} J {v["J"]}  q {v["q"]}  t_sd {v["t_sd"]}  wAUC {v["auc_within"]}  signs_same {v["same_label_sign"]}  c10agree {v["c10_sign_agree"]}')

# 2) PRMBench vs Socratic, like with like (stored per-answer z R0 on both) and R1 vs Socratic R0
print('\n== PRMBench vs Socratic (same PRM): |delta q|, |delta t_sd| per channel; median over 4 PRMs')
for pr in ('R0', 'R1'):
    rows = {}
    for ch in chans('socratic', 'R0'):
        dq, dt, ds = [], [], []
        for p in PRMS:
            a, s = A[f'prmbench|{p}|{pr}'][ch], A[f'socratic|{p}|R0'][ch]
            dq.append(s['youden_q'] - a['youden_q']); dt.append(s['youden_t_sd'] - a['youden_t_sd']); ds.append(a['label_sign'] == s['label_sign'])
        rows[ch] = dict(dq=np.round(dq, 3).tolist(), dt_sd=np.round(dt, 3).tolist(), same_sign=ds)
    out[f'crossbench|prmbench_{pr}_vs_socratic_R0'] = rows
    print(f' PRMBench {pr} vs Socratic R0: median |dq| {np.median([abs(x) for v in rows.values() for x in v["dq"]]):.3f}, '
          f'median |dt_sd| {np.median([abs(x) for v in rows.values() for x in v["dt_sd"]]):.3f}, same label sign {sum(sum(v["same_sign"]) for v in rows.values())}/{4 * len(rows)}')
    for ch, v in rows.items():
        print(f'    {ch:30s} dq {v["dq"]}  dt_sd {v["dt_sd"]}  same_sign {v["same_sign"]}')

# 3) dependence on the answer's error fraction (high f_a bin minus low f_a bin)
print('\n== error-fraction effect: Youden (high f_a > .35) minus (low f_a <= .15), and error-step mean in SD units, per representation')
for b, r in REPS:
    rows = {}
    for ch in chans(b, r):
        dt, dq, em = [], [], []
        for p in PRMS:
            bb = A[f'{b}|{p}|{r}'][ch]['by_errfrac']
            if 'low' in bb and 'high' in bb:
                dt.append(bb['high']['t_sd'] - bb['low']['t_sd']); dq.append(bb['high']['q_pooled'] - bb['low']['q_pooled'])
                em.append([bb['low']['err_mean_sd'], bb['high']['err_mean_sd'], bb['low']['valid_mean_sd'], bb['high']['valid_mean_sd']])
        rows[ch] = dict(dt_sd=np.round(dt, 3).tolist(), dq=np.round(dq, 3).tolist(), err_valid_means_low_high=np.round(em, 3).tolist())
    out[f'errfrac|{b}|{r}'] = rows
    alldt = [abs(x) for v in rows.values() for x in v['dt_sd']]; alldq = [abs(x) for v in rows.values() for x in v['dq']]
    print(f'{b:8s} {r:3s}: median |dt_sd| {np.median(alldt):.3f}  median |dq| {np.median(alldq):.3f}  (n={len(alldt)} channel-PRM pairs)')
    for ch, v in rows.items():
        print(f'    {ch:30s} dt_sd {v["dt_sd"]}  dq {v["dq"]}')
(HERE / 'STABILITY.json').write_text(json.dumps(out, indent=1, default=float))

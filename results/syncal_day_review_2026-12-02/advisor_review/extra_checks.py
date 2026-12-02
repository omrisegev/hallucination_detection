"""Extra checks (own code).
1. Q4: the 6 head-swap configurations of the 2026-12-01 review on PB dev, and two winner's-curse estimates for
   picking the best of them (bootstrap bias of the max; in-bag minus out-of-bag optimism of the in-bag winner).
2. Q4/Q5: operating-point placement on PB dev: the matched-count F1 versus each score's label-optimal tau (dev only).
3. Q7: Step 534 test claim 'L-SML over the simple mean: +2.42 PB, +0.90 PRMB'.
"""
import json
import sys

import numpy as np

SCR = ('/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
       '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review')
sys.path.insert(0, SCR)
import common as C  # noqa: E402

out = {}
lab = C.labels('processbench', 'dev')
off, y, sub = lab['off'], lab['lab'], lab['sub']
n = len(off) - 1
W, gi, G = C.boot_weights(lab['group'])
ans = np.repeat(np.arange(n), np.diff(off))

# ---------------------------------------------------------------- 1. head swap
z = np.load(C.ROOT + '/results/claude_review_codex_integration_2026-12-01/processbench_arm_scores.npz', allow_pickle=False)


def answer_max(gap, s):
    m = np.full(n, -np.inf)
    np.maximum.at(m, ans[gap], s[gap])
    return m


def run(gap, s2, target=0.6743):
    gap = gap.astype(bool)
    tau = np.quantile(answer_max(gap, s2), 1 - target)
    return C.first_flag(gap & (s2 > tau), off)


base = run(z['syncal_gap'], z['syncal_s2'])
f_base = C.pb_f1_boot(base, y, sub, gi, W)[0]
cfg = {}
for arm in ('step_position', 'step_and_token_position'):
    for name, gap, s2 in (('new GAP + old gate', z[f'{arm}_gap'], z['syncal_s2']),
                          ('old GAP + new gate', z['syncal_gap'], z[f'{arm}_s2']),
                          ('new GAP + new gate', z[f'{arm}_gap'], z[f'{arm}_s2'])):
        cfg[f'{arm} | {name}'] = C.pb_f1_boot(run(gap, s2), y, sub, gi, W)[0] - f_base
D = np.array(list(cfg.values()))                       # (6, draws+1)
out['head_swap_deltas'] = {k: C.summarize(v) for k, v in cfg.items()}
best = int(np.argmax(D[:, 0]))
out['head_swap_best'] = list(cfg)[best]
bias_max = float(np.mean(D[:, 1:].max(axis=0)) - D[:, 0].max())
# out-of-bag optimism: choose the winner in-bag, evaluate it on the groups not drawn
oob_gap = []
p_cfg = []
for arm in ('step_position', 'step_and_token_position'):
    for gap, s2 in ((z[f'{arm}_gap'], z['syncal_s2']), (z['syncal_gap'], z[f'{arm}_s2']), (z[f'{arm}_gap'], z[f'{arm}_s2'])):
        p_cfg.append(run(gap, s2))
Wo = (W[1:] == 0).astype(float)
oob = np.array([C.pb_f1_boot(p, y, sub, gi, Wo)[0] - C.pb_f1_boot(base, y, sub, gi, Wo)[0] for p in p_cfg])  # (6, draws)
win = D[:, 1:].argmax(axis=0)
inbag_win = D[win, 1 + np.arange(D.shape[1] - 1)]
oob_win = oob[win, np.arange(oob.shape[1])]
oob_fixed = oob[best]                                  # the configuration actually chosen, no re-selection
out['winners_curse'] = dict(
    bootstrap_bias_of_max=round(bias_max, 3),
    inbag_minus_oob_for_inbag_winner=round(float(np.mean(inbag_win - oob_win)), 3),
    inbag_minus_oob_for_fixed_best=round(float(np.mean(D[best, 1:] - oob_fixed)), 3),
    median_oob_delta_of_inbag_winner=round(float(np.median(oob_win)), 3),
    share_draws_winner_is_chosen_config=round(float(np.mean(win == best)), 3))

# ---------------------------------------------------------------- 2. operating point (dev only)
fz = np.load(C.FROZEN534.format('processbench', 'dev'), allow_pickle=False)
FZ = json.load(open(C.ROOT + '/results/ssl_corrected_global_score_v1_2026-12-01/FREEZE.json'))
thr = FZ['benchmarks']['processbench']['sides']['dev']['thresholds']
gap = fz['gap'].astype(bool)
W1 = np.ones((1, G))
op = {}
for key, sc, arm in (('original', 'score_original', 'syncal_frozen'), ('corrected', 'score_corrected', 'corrected_global')):
    s = fz[sc]
    vals = np.unique(s[gap])
    cands = np.r_[vals[0] - 1, (vals[:-1] + vals[1:]) / 2, vals[-1] + 1]
    f = np.array([C.pb_f1_boot(C.first_flag(gap & (s > t), off), y, sub, gi, W1)[0][0] for t in cands])
    i = int(np.argmax(f))
    at = C.pb_f1_boot(C.first_flag(gap & (s > thr[arm]), off), y, sub, gi, W1)[0][0]
    op[key] = dict(matched_count_tau=thr[arm], matched_count_F1=round(float(at), 3),
                   label_optimal_tau=round(float(cands[i]), 4), label_optimal_F1=round(float(f[i]), 3),
                   gap_to_optimum=round(float(f[i] - at), 3), n_thresholds=int(len(cands)))
op['ceiling_to_ceiling_delta'] = round(op['corrected']['label_optimal_F1'] - op['original']['label_optimal_F1'], 3)
out['operating_point_dev'] = op

# ---------------------------------------------------------------- 3. Step 534 test: L-SML vs simple mean
res = {}
for bench in ('processbench', 'prmbench'):
    lt = C.labels(bench, 'test')
    ft = np.load(C.FROZEN534.format(bench, 'test'), allow_pickle=False)
    Wt, git, Gt = C.boot_weights(lt['group'])
    vals = {}
    for a in ('corrected_global', 'corrected_global_mean'):
        fl = ft[a].astype(bool)
        if bench == 'processbench':
            vals[a] = C.pb_f1_boot(C.first_flag(fl, lt['off']), lt['lab'], lt['sub'], git, Wt)[0]
        else:
            vals[a] = C.prmscore_boot(fl, lt['err'], lt['keep'], lt['off'], git, Wt)
    res[bench] = C.summarize(vals['corrected_global'] - vals['corrected_global_mean'])
out['step534_test_lsml_minus_mean'] = res

print(json.dumps(out, indent=1))
json.dump(out, open(SCR + '/extra_checks.json', 'w'), indent=1)

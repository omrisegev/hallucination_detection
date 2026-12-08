"""P2-lite final analysis (5 runs approved 2026-12-07 07:12 UTC: grpo s1, mask s1/s2, random s1/s2, 130 steps).

Primary: Average@8 on the 1000 held-out questions (eval/<run>_holdout_n8.json, base in eval/base_holdout_n8.json).
Comparisons (paired over the same questions, 10,000 bootstrap resamples of questions, seed 0):
  mask - random   (both seeds averaged per question)     <- the pre-registered contrast: same penalized tokens, placement differs
  mask - grpo     (grpo has one seed)
  random - grpo
  each run - base
Seed-level numbers are listed beside the arm means: with 2 seeds per arm the bootstrap covers question noise only,
not training-seed noise, and the report must say so.
Training curves from runs/<run>/metrics.jsonl: score, entropy, response length, and for mask/random arms the share of
wrong answers with no flag (a rise in the mask arm only would indicate the policy hiding its errors from the scorer).
python analyze.py RL_DIR OUT_JSON"""
import json, os, sys
import numpy as np

RL, OUT = sys.argv[1], sys.argv[2]
RUNS = {'grpo': ['main_grpo_s1'], 'mask': ['main_mask_s1', 'main_mask_s2'], 'random': ['main_random_s1', 'main_random_s2']}


def load_eval(name):
    d = json.load(open(os.path.join(RL, 'eval', f'{name}_holdout_n8.json')))
    return d, d['per_question']


base, base_q = load_eval('base')
qids = sorted(base_q)
res = {'base': {k: base[k] for k in ('avg_at_n', 'pass_at_n', 'mean_tokens', 'frac_max_len')}, 'runs': {}, 'arms': {}, 'contrasts': {}}
perq = {}
for arm, runs in RUNS.items():
    mats = []
    for r in runs:
        d, q = load_eval(r)
        assert sorted(q) == qids, r
        res['runs'][r] = {k: d[k] for k in ('avg_at_n', 'pass_at_n', 'mean_tokens', 'frac_max_len')}
        mats.append(np.array([q[i] for i in qids]))
    perq[arm] = np.mean(mats, 0)
    res['arms'][arm] = dict(avg_at_n=float(perq[arm].mean() * 100), seeds=[res['runs'][r]['avg_at_n'] for r in runs])
perq['base'] = np.array([base_q[i] for i in qids])
rng = np.random.default_rng(0)
idx = rng.integers(0, len(qids), size=(10000, len(qids)))
for a, b in [('mask', 'random'), ('mask', 'grpo'), ('random', 'grpo'), ('mask', 'base'), ('random', 'base'), ('grpo', 'base')]:
    diff = perq[a] - perq[b]
    boot = diff[idx].mean(1) * 100
    res['contrasts'][f'{a}-{b}'] = dict(diff_pp=float(diff.mean() * 100), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                        p_le0=float((boot <= 0).mean()), n_questions=len(qids))
def load_metrics(rdir):
    """All metric files of a run (verl's logger overwrote metrics.jsonl at the 2026-12-07 restart, so steps 1-20 of
    that segment are gone; later restarts keep metrics.jsonl.before_restart_*). For a step logged twice, the latest
    file wins: the training that continued is the one after the resume."""
    import glob
    files = sorted(glob.glob(os.path.join(rdir, 'metrics.jsonl*')), key=os.path.getmtime)
    by_step = {}
    for f in files:
        if 'snapshot' in f:
            continue
        for l in open(f):
            x = json.loads(l)
            by_step[x['step']] = x
    return [by_step[k] for k in sorted(by_step)]


def p2_from_records(rdir):
    """p2 fractions per step from steps/step_<n>_<pid>_<t0>.jsonl.gz (one row per targeted rollout). A step scored
    twice (before and after a preemption) keeps the later file, i.e. the run that continued."""
    import glob, gzip, re
    latest = {}
    for f in glob.glob(os.path.join(rdir, 'steps', 'step_*.jsonl.gz')):
        m = re.search(r'step_(\d+)_\d+_(\d+)\.jsonl\.gz$', f)
        s, t = int(m.group(1)), int(m.group(2))
        if s not in latest or t > latest[s][0]:
            latest[s] = (t, f)
    out = {}
    for s, (_, f) in sorted(latest.items()):
        recs = [json.loads(l) for l in gzip.open(f, 'rt')]
        n = max(len(recs), 1)
        out[s] = {'noflag': sum(r['mode'] == 'fallback_noflag' for r in recs) / n,
                  'unparsed': sum(r['mode'] == 'fallback_unparsed' for r in recs) / n,
                  'masked': sum(r['mode'] in ('mask', 'random') for r in recs) / n, 'targets': len(recs)}
    return out


curves = {}
for runs in RUNS.values():
    for r in runs:
        rows = load_metrics(os.path.join(RL, 'runs', r))
        if r != 'main_grpo_s1':
            res.setdefault('p2_records', {})[r] = p2_from_records(os.path.join(RL, 'runs', r))
        keys = ['critic/score/mean', 'actor/entropy', 'response_length/mean', 'p2/frac_noflag', 'p2/frac_unparsed',
                'p2/frac_masked', 'p2/penalized_token_frac', 'p2/random_to_detector_tokens', 'timing_s/step']
        curves[r] = {k: [x['data'].get(k) for x in rows] for k in keys}
        curves[r]['step'] = [x['step'] for x in rows]
        n = len(rows)
        res['runs'][r]['n_steps'] = n
        for k in ('p2/frac_noflag', 'critic/score/mean'):
            v = [x for x in curves[r][k] if x is not None]
            if v:
                res['runs'][r][k + '_first20'] = float(np.mean(v[:20]))
                res['runs'][r][k + '_last20'] = float(np.mean(v[-20:]))
res['curves'] = curves
json.dump(res, open(OUT, 'x'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'curves'}, indent=1))

"""TAU recalibration diagnostic at step 40 (Omri 2026-12-08 06:34 UTC "לבדוק כיול ב-40"), PC part (CPU).
For each step-40 policy RUN (its own Stage-A-prompt rollouts, teacher-forced through itself):
  1. run_any.py (SynCal-corrected-simple-v1, UNCHANGED, label-free) on its STEPS C/V3/V4 -> recalibrated PARAMS + TAU
  2. frozen_apply.py on STEPS C twice: the frozen Stage-A B-self PARAMS/TAU (= what training uses) and the recalibrated ones
  3. evaluation only (reads the verifier labels): among wrong parsed rollouts the share with NO flagged step (noflag),
     among correct parsed rollouts the share with >=1 flag; reference = the base model's Stage-A rollouts (frozen flags).
Paired-by-question bootstrap (10,000) for mask - random contrasts.
python recal_analyze.py --root ROOT --runs main_mask_s1 main_random_s1 --out RECAL40_RESULTS.json"""
import argparse, json, os, subprocess, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P2 = os.path.dirname(HERE)
RUN_ANY = 'C:/Users/omris/TAU/wt_syncal_simple/results/syncal_simple_frozen_v1_2026-12-03/run_any.py'
STAGEA = 'C:/Users/omris/TAU/hd_collection_data/vppo_first_error_v1'


def sh(cmd):
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def flags_apply(steps, params, tau, out):
    if not os.path.exists(out):
        sh([sys.executable, '-B', os.path.join(P2, 'frozen_apply.py'), '--recipe-dir', os.path.join(P2, 'frozen', 'cgcp'),
            '--params', params, '--tau', repr(tau), '--steps', steps, '--out', out, '--gate-tol', '2e-6'])
    return {u: a['flagged'] for u, a in json.load(open(out))['answers'].items()}


def per_answer(flags, labels, parsed):
    rows = []
    for u in parsed:
        rows.append(dict(uid=u, qid=u.rsplit('_r', 1)[0], wrong=not labels[u]['correct'], nflag=len(flags[u])))
    return rows


def summary(rows):
    w = [r for r in rows if r['wrong']]; c = [r for r in rows if not r['wrong']]
    return dict(n_parsed=len(rows), n_wrong=len(w), n_correct=len(c),
                noflag_wrong=float(np.mean([r['nflag'] == 0 for r in w])) if w else None,
                anyflag_correct=float(np.mean([r['nflag'] > 0 for r in c])) if c else None,
                mean_flags_wrong=float(np.mean([r['nflag'] for r in w])) if w else None,
                mean_flags_correct=float(np.mean([r['nflag'] for r in c])) if c else None)


def by_q(rows, key):
    d = defaultdict(list)
    for r in rows:
        if key == 'noflag_wrong' and r['wrong']:
            d[r['qid']].append(r['nflag'] == 0)
        if key == 'anyflag_correct' and not r['wrong']:
            d[r['qid']].append(r['nflag'] > 0)
    return d


def boot_diff(ra, rb, key, B=10000, seed=0):
    """Difference of pooled shares a - b, questions resampled jointly (same 300 prompts in both runs)."""
    da, db = by_q(ra, key), by_q(rb, key)
    qs = sorted(set(da) | set(db))
    sa = np.array([sum(da.get(q, [])) for q in qs], float); na = np.array([len(da.get(q, [])) for q in qs], float)
    sb = np.array([sum(db.get(q, [])) for q in qs], float); nb = np.array([len(db.get(q, [])) for q in qs], float)
    pt = sa.sum() / na.sum() - sb.sum() / nb.sum()
    idx = np.random.default_rng(seed).integers(0, len(qs), (B, len(qs)))
    bs = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return dict(diff=float(pt), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n_questions=len(qs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    frozen = json.load(open(os.path.join(P2, 'frozen', 'RUN_vppo_self.json')))
    fparams, ftau = os.path.join(P2, 'frozen', 'PARAMS_vppo_self.npz'), frozen['TAU']
    res = dict(recipe='SynCal-corrected-simple-v1 (run_any.py unchanged)', frozen_tau=ftau, runs={})
    rows_all = {}
    # reference: base model, Stage-A rollouts, frozen B-self flags (the calibration it was fitted on)
    z = np.load(os.path.join(STAGEA, 'syncal_self', 'EVERY_WRONG_vppo_self.npz'))
    fl = {str(u): int(z['flags'][z['off'][j]:z['off'][j + 1]].sum()) for j, u in enumerate(z['uids'])}
    lab = json.load(open(os.path.join(STAGEA, 'rollouts', 'evaluator_only', 'labels.json')))
    rows = [dict(uid=u, qid=u.rsplit('_r', 1)[0], wrong=not lab[u]['correct'], nflag=n) for u, n in fl.items()]
    rows_all['base_stageA'] = rows
    res['base_stageA_frozen'] = summary(rows) | dict(note='HF-generate rollouts of the base model; flags = EVERY_WRONG_vppo_self.npz')
    for R in a.runs:
        D = os.path.join(a.root, R)
        st = {V: os.path.join(D, 'steps', f'STEPS_processbench_{V}_gate2e-6.npz') for V in ('C', 'V3', 'V4')}
        sc = {V: os.path.join(D, 'inputs', f'SIDECAR_vppo_{V}.jsonl') for V in ('V3', 'V4')}
        sy = os.path.join(D, 'syncal')
        name = f'recal40_{R}'
        if not os.path.exists(os.path.join(sy, f'RUN_{name}.json')):
            sh([sys.executable, '-B', RUN_ANY, '--target', 'processbench', '--name', name, '--steps-c', st['C'],
                '--steps-v3', st['V3'], '--steps-v4', st['V4'], '--sidecar-v3', sc['V3'], '--sidecar-v4', sc['V4'],
                '--subset-mode', 'single', '--out', sy])
        rr = json.load(open(os.path.join(sy, f'RUN_{name}.json')))
        f_frozen = flags_apply(st['C'], fparams, ftau, os.path.join(D, 'FLAGS_frozen.json'))
        f_recal = flags_apply(st['C'], os.path.join(sy, f'PARAMS_{name}.npz'), rr['TAU'], os.path.join(D, 'FLAGS_recal.json'))
        labels = json.load(open(os.path.join(D, 'rollouts', 'evaluator_only', 'labels.json')))
        parsed = [x['uid'] for x in json.load(open(os.path.join(D, 'rollouts', 'answers.json')))]
        assert set(parsed) == set(f_frozen) == set(f_recal), 'flag files and parsed rollouts differ'
        rf, rc = per_answer(f_frozen, labels, parsed), per_answer(f_recal, labels, parsed)
        rows_all[R + '/frozen'], rows_all[R + '/recal'] = rf, rc
        rep = json.load(open(os.path.join(D, 'rollouts', 'ROLLOUT_REPORT.json')))
        res['runs'][R] = dict(rollouts=dict(n=rep['n_rollouts'], parsed=rep['n_parsed'], acc_all=rep['acc_all'],
                                            truncated=rep['n_length_truncated']),
                              recal=dict(TAU=rr['TAU'], n_pairs=rr['n_pairs'], pseudo_metric_max=rr['pseudo_metric_max'],
                                         syncal_tau=rr['syncal_tau']),
                              frozen_flags=summary(rf), recal_flags=summary(rc),
                              recal_minus_frozen_noflag_wrong=boot_diff(rc, rf, 'noflag_wrong'))
    if len(a.runs) == 2:
        m, r = a.runs
        res['contrasts'] = {f'{m} - {r}': {k: boot_diff(rows_all[f'{m}/{k}'], rows_all[f'{r}/{k}'], 'noflag_wrong')
                                           for k in ('frozen', 'recal')}}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""Stage A of the error-type check (Omri 2026-12-09 "א וב"): automatic redundancy / circularity PROXIES on the answers of
the step-40 policies to the 300 calibration questions (recal40/<run>/rollouts, gen_rollouts.py) and of the base model
(Stage A rollouts). CPU only. Labels are used only to split wrong / correct answers.
Per answer (parsed answers only):
  n_steps, chars
  dup_frac       share of steps 2..n whose word set has Jaccard >= 0.7 with SOME earlier step (near-repeat)
  restate_frac   share of steps whose words are >= 80% words of the question and that add no new number (restating)
  eq_repeat_frac share of steps with >=1 equation ('a = b' segment) where EVERY equation already appeared earlier
Bootstrap over questions (10,000) for arm differences of the per-answer means, wrong answers.
python redundancy_proxies.py OUT.json name=rollouts.jsonl:labels.json [...]"""
import json, re, sys
from collections import defaultdict
import numpy as np

W = re.compile(r'[a-z]+|\d+(?:\.\d+)?')
NUM = re.compile(r'\d+(?:\.\d+)?')
EQ = re.compile(r'([^=\n]{1,60}=[^=\n]{1,60})')


def norm_eq(s):
    return re.sub(r'\s+', '', s).strip('$.,;:')


def answer_stats(r):
    steps, q = r['steps'], set(W.findall(r['problem'].lower()))
    qn = set(NUM.findall(r['problem']))
    S = [set(W.findall(s.lower())) for s in steps]
    dup = sum(any(len(S[i] & S[j]) / max(1, len(S[i] | S[j])) >= 0.7 for j in range(i)) for i in range(1, len(S)))
    restate = sum((len(s & q) / max(1, len(s)) >= 0.8) and not (set(NUM.findall(t)) - qn) for s, t in zip(S, steps))
    seen, eqrep, eqsteps = set(), 0, 0
    for t in steps:
        eqs = {norm_eq(e) for e in EQ.findall(t)}
        if eqs:
            eqsteps += 1
            eqrep += eqs <= seen
            seen |= eqs
    n = len(steps)
    return dict(n_steps=n, chars=len(r['response']), dup_frac=dup / max(1, n - 1), restate_frac=restate / n,
                eq_repeat_frac=eqrep / max(1, eqsteps))


KEYS = ('n_steps', 'chars', 'dup_frac', 'restate_frac', 'eq_repeat_frac')


def main():
    out, rows = {}, {}
    for spec in sys.argv[2:]:
        name, paths = spec.split('=', 1)
        rp, lp = paths.split(':')
        lab = json.load(open(lp))
        R = [json.loads(l) for l in open(rp)]
        rows[name] = [dict(qid=r['qid'], wrong=not lab[r['uid']]['correct'], **answer_stats(r)) for r in R if r['steps']]
        out[name] = {}
        for grp in ('wrong', 'correct'):
            rs = [x for x in rows[name] if x['wrong'] == (grp == 'wrong')]
            out[name][grp] = dict(n=len(rs), **{k: float(np.mean([x[k] for x in rs])) for k in KEYS},
                                  any_dup=float(np.mean([x['dup_frac'] > 0 for x in rs])))
    names = list(rows)
    rng = np.random.default_rng(0)
    out['contrasts_wrong'] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = {}
            for k in KEYS:
                da, db = defaultdict(list), defaultdict(list)
                for x in rows[a]:
                    if x['wrong']: da[x['qid']].append(x[k])
                for x in rows[b]:
                    if x['wrong']: db[x['qid']].append(x[k])
                qs = sorted(set(da) | set(db))
                sa = np.array([sum(da.get(q, [])) for q in qs]); na = np.array([len(da.get(q, [])) for q in qs])
                sb = np.array([sum(db.get(q, [])) for q in qs]); nb = np.array([len(db.get(q, [])) for q in qs])
                idx = rng.integers(0, len(qs), (10000, len(qs)))
                bs = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
                res[k] = dict(diff=float(sa.sum() / na.sum() - sb.sum() / nb.sum()),
                              ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
            out['contrasts_wrong'][f'{a} - {b}'] = res
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(json.dumps({n: out[n] for n in names}, indent=1))


if __name__ == '__main__':
    main()

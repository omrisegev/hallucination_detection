"""S2 of the ReTraceQA telemetry run: synthetic known-error variants V3 and V4 for every parent (plan D4-D6, approved by
Omri 2026-12-19). Same rules as results/ssl_one_experiment_v1/make_variants_v34.py (its editable_numbers/edit_number are
imported unchanged); differences, all forced by the data:
  - parents = all 2,421 answers (both split sides; building variants reads no label);
  - V4 donors = the S1 donor traces of the same question (gen_donors.py), which are not parents themselves;
  - group = the question (one trace per question in ReTraceQA).
V3: k uniform over non-empty steps 2..n with an editable number; the LAST editable number of step k changes by +-1.
V4: k uniform over non-empty steps 2..n; step k := a donor step (whitespace-normalized text differs from every parent
    step, donor position != k). Levels L0 rel. position +-.2, L1 +-.4, L2 any; length always +-40%; prefer unused donor
    steps, then used < 3 times, then any. No donor -> skip.
Outputs (--out, never overwritten): rtq_V3_answers.json, rtq_V4_answers.json (driver inputs), rtq_preC_V3/V4_answers.json
(parents of the first 12 rows, preflight), SIDECAR_V3/V4.jsonl, VARIANTS_RTQ_REPORT.json.
"""
import argparse, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ssl_one_experiment_v1'))
from make_variants_v34 import editable_numbers, edit_number, norm   # noqa: E402  (frozen V3 rule)

SEED, N_PRE = 20261219, 12
KEEP = ('question', 'system', 'benchmark', 'subset', 'generator', 'group', 'side')


def make_v3(P):
    rng = np.random.default_rng([SEED, 3]); out = {}
    for i in rng.permutation(len(P)):
        steps = P[i]['steps']; n = len(steps)
        cand = {k: editable_numbers(steps[k - 1]) for k in range(2, n + 1) if steps[k - 1].strip()}
        ks = [k for k, v in cand.items() if v]
        if not ks: out[i] = dict(skip='no editable number in steps 2..n'); continue
        k = int(rng.choice(ks)); s, e, old = cand[k][-1]; new = edit_number(old, rng)
        t = steps[k - 1]; nt = t[:s] + new + t[e:]; assert nt != t
        ns = list(steps); ns[k - 1] = nt
        out[i] = dict(steps=ns, k=k, old=old, new=new, char_start=s, n_eligible_steps=len(ks),
                      rel_parent=round((k - 1) / (n - 1), 3))
    return out


def make_v4(P, donors):
    rng = np.random.default_rng([SEED, 4]); out = {}; used = Counter()
    levels = [(.2, .4), (.4, .4), (None, .4)]
    for i in rng.permutation(len(P)):
        r = P[i]; steps = r['steps']; n = len(steps)
        ks = [k for k in range(2, n + 1) if steps[k - 1].strip()]
        sib = [s for s in donors.get(r['uid'], {}).get('samples', []) if s['passed']]
        if not sib: out[i] = dict(skip='no donor trace for the question'); continue
        k = int(rng.choice(ks)); rel = (k - 1) / (n - 1); L = float(len(steps[k - 1])); pn = {norm(t) for t in steps}
        cand = [(s['gen_index'], j, j / (len(s['steps']) - 1), len(t)) for s in sib for j, t in enumerate(s['steps'])
                if t.strip() and j + 1 != k and norm(t) not in pn]
        pick = None
        for lev, (dp, dl) in enumerate(levels):
            c = [x for x in cand if abs(x[3] - L) <= dl * L and (dp is None or abs(x[2] - rel) <= dp + 1e-12)]
            if not c: continue
            u = np.array([used[(r['uid'], x[0], x[1])] for x in c])
            for tier in (u == 0, u < 3, np.ones(len(c), bool)):
                if tier.any(): pick = c[int(rng.choice(np.flatnonzero(tier)))]; break
            if pick: break
        if pick is None: out[i] = dict(skip='no donor step within length +-40%'); continue
        g, j, rd, ld = pick; used[(r['uid'], g, j)] += 1
        dsteps = next(s['steps'] for s in sib if s['gen_index'] == g)
        ns = list(steps); ns[k - 1] = dsteps[j]
        out[i] = dict(steps=ns, k=k, donor_gen_index=g, donor_step=j + 1, relax_level=lev, n_candidates=len(cand),
                      n_donor_traces=len(sib), len_ratio=round(ld / L, 3), rel_parent=round(rel, 3), rel_donor=round(rd, 3))
    return out


def write_new(path, text):
    if path.exists(): sys.exit(f'REFUSING to overwrite {path}')
    tmp = path.with_name(path.name + '.tmp'); tmp.write_text(text); tmp.rename(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--answers', required=True)
    ap.add_argument('--donors-dir', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = json.load(open(a.answers)); donors = {}
    for f in sorted(Path(a.donors_dir).glob('donors_*.json')):
        if f.name.endswith('.manifest.json'): continue
        man = json.load(open(f.with_name(f.stem + '.manifest.json')))
        if not man['complete']: sys.exit(f'donors incomplete: {f}')
        donors.update(json.load(open(f)))
    gens = {r['generator'] for r in P}
    rep = dict(seed=SEED, n_parents=len(P), donor_files=len(gens), questions_with_donor_file=sum(r['uid'] in donors for r in P))
    if rep['questions_with_donor_file'] != len(P): sys.exit('a question has no donor record: stop (run S1 for all generators)')
    for V, D in (('V3', make_v3(P)), ('V4', make_v4(P, donors))):
        rows, lines, pre = [], [], []
        for i in range(len(P)):
            d, p = D[i], P[i]; line = dict(uid=f"{p['uid']}__{V.lower()}", parent_uid=p['uid'], variant=V,
                                          generator=p['generator'], subset=p['subset'], side=p['side'])
            if 'skip' in d: line['skip'] = d['skip']; lines.append(line); continue
            line.update({k: v for k, v in d.items() if k != 'steps'}); lines.append(line)
            rows.append(dict(uid=line['uid'], steps=d['steps'], source_id=p['uid'], **{k: p[k] for k in KEEP}))
            if len(pre) < N_PRE: pre.append(p)
        write_new(out / f'rtq_{V}_answers.json', json.dumps(rows))
        write_new(out / f'rtq_preC_{V}_answers.json', json.dumps(pre))
        write_new(out / f'SIDECAR_{V}.jsonl', ''.join(json.dumps(s) + '\n' for s in lines))
        built = [s for s in lines if 'skip' not in s]
        info = dict(rows=len(built), share=round(len(built) / len(P), 4), skipped=dict(Counter(s['skip'] for s in lines if 'skip' in s)),
                    by_generator=dict(Counter(s['generator'] for s in built)), by_subset=dict(Counter(s['subset'] for s in built)),
                    k_rel_mean=float(np.mean([s['rel_parent'] for s in built])) if built else None)
        if V == 'V4' and built:
            info['relax_level'] = dict(Counter(s['relax_level'] for s in built))
            info['len_ratio_median'] = float(np.median([s['len_ratio'] for s in built]))
        rep[V] = info; print(V, json.dumps(info), flush=True)
    write_new(out / 'VARIANTS_RTQ_REPORT.json', json.dumps(rep, indent=1)); print('DONE', out)


if __name__ == '__main__':
    main()

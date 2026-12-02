"""Red team B: population coverage audit of the corrected-global claim. Reads only raw data, FREEZE.json is not needed.
Independent numpy implementation (no project code imported)."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path('/Users/osegev/Desktop/hallucination_detection')
EXP = ROOT / 'results/ssl_corrected_global_score_v1_2026-12-01'
FILES = dict(
    pb_test=EXP / 'FROZEN_processbench_test.npz', prmb_test=EXP / 'FROZEN_prmbench_test.npz',
    pb_dev=EXP / 'FROZEN_processbench_dev.npz', prmb_dev=EXP / 'FROZEN_prmbench_dev.npz',
    gold=ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json',
    answers=ROOT / 'results/prm_boost_processbench_v1/inputs/answers.json',
    prmb_labels=ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/prmbench_C_labels.json',
    split=ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/metadata/SPLIT.json',
    steps_pb=ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_processbench_C.npz',
    steps_prmb=ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/inputs/steps/STEPS_prmbench_C.npz',
    half_pb=ROOT / 'results/ssl_step_threshold_v1/out/PHASE1_TEST_FLAGS.npz',
    half_prmb=ROOT / 'results/ssl_step_threshold_v1/out/PRMB_PHASE1_TEST_FLAGS.npz',
)
SUBSETS = ('gsm8k', 'math', 'olympiadbench', 'omnimath')
ARMS = ('syncal_frozen', 'corrected_global', 'corrected_global_mean', 'corrected_global_change_point', 'syncal_change_point')
SEED, DRAWS = 20261118, 2000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pred_first(flags, off):
    out = np.full(len(off) - 1, -1)
    for j in range(len(off) - 1):
        f = np.flatnonzero(flags[off[j]:off[j + 1]])
        if f.size:
            out[j] = f[0]
    return out


def pb_f1(pred, lab, sub, mask=None):
    mask = np.ones(len(lab), bool) if mask is None else mask
    per = {}
    for s in SUBSETS:
        e = mask & (sub == s) & (lab >= 0)
        c = mask & (sub == s) & (lab < 0)
        ea = 100 * np.mean(pred[e] == lab[e]) if e.any() else np.nan
        ca = 100 * np.mean(pred[c] == -1) if c.any() else np.nan
        per[s] = dict(EA=ea, CA=ca, F1=2 * ea * ca / (ea + ca) if (ea + ca) > 0 else 0., n_err=int(e.sum()), n_clean=int(c.sum()))
    return float(np.mean([per[s]['F1'] for s in SUBSETS])), per


def prmscore(err, flags, pool):
    yv, pv = ~err, ~flags
    tp = np.sum(yv & pv & pool); fp = np.sum(~yv & pv & pool); tn = np.sum(~yv & ~pv & pool); fn = np.sum(yv & ~pv & pool)
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.
    f1n = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.
    return 50 * (f1p + f1n), (int(tp), int(fp), int(tn), int(fn))


def boot_weights(groups):
    u, gi = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    G = len(u)
    W = np.vstack([np.ones(G)] + [np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(DRAWS)]).astype(float)
    return u, gi, W


def pb_boot(pred, lab, sub, gi, W):
    G = W.shape[1]
    F1 = np.zeros(len(W))
    hit = (pred == lab).astype(float)
    for s in SUBSETS:
        e = (sub == s) & (lab >= 0); c = (sub == s) & (lab < 0)
        he = np.bincount(gi[e], hit[e], G); ne = np.bincount(gi[e], None, G)
        hc = np.bincount(gi[c], (pred[c] == -1).astype(float), G); nc = np.bincount(gi[c], None, G)
        ea = 100 * (W @ he) / np.maximum(W @ ne, 1); ca = 100 * (W @ hc) / np.maximum(W @ nc, 1)
        F1 += np.where(ea + ca > 0, 2 * ea * ca / np.maximum(ea + ca, 1e-12), 0) / 4
    return F1


def prm_boot(err, flags, pool, off, gi, W):
    yv, pv = ~err, ~flags
    cols = np.column_stack([yv & pv & pool, ~yv & pv & pool, ~yv & ~pv & pool, yv & ~pv & pool]).astype(float)
    per_ans = np.add.reduceat(cols, off[:-1], axis=0)
    Cg = np.zeros((W.shape[1], 4)); np.add.at(Cg, gi, per_ans)
    C = W @ Cg
    tp, fp, tn, fn = C.T
    return 50 * (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn))


def ci(d):
    return [round(float(np.percentile(d[1:], 2.5)), 3), round(float(np.percentile(d[1:], 97.5)), 3)]


def norm_ws(t):
    return re.sub(r'\s+', ' ', t).strip()


def main():
    out = {'sha256': {k: sha(v) for k, v in FILES.items()}}
    split_all = json.loads(FILES['split'].read_text())
    gold = {r['uid']: r for r in json.loads(FILES['gold'].read_text())}
    answers = {r['uid']: r for r in json.loads(FILES['answers'].read_text())}
    plab = {r['idx']: r for r in json.loads(FILES['prmb_labels'].read_text())}
    print('gold rows', len(gold), 'answers rows', len(answers), 'prmb label rows', len(plab))

    for bench, key, steps_key, half_key in (('processbench', 'pb', 'steps_pb', 'half_pb'), ('prmbench', 'prmb', 'steps_prmb', 'half_prmb')):
        print('=' * 30, bench)
        sp = split_all[bench]
        T = npz(FILES[f'{key}_test']); Dv = npz(FILES[f'{key}_dev'])
        S = npz(FILES[steps_key]); H = npz(FILES[half_key])
        uids_t = T['uids'].astype(str); uids_d = Dv['uids'].astype(str); off = T['off']
        split_test = {u for u, (g, s) in sp.items() if s == 'test'}
        split_dev = {u for u, (g, s) in sp.items() if s == 'dev'}
        print('split sides', Counter(s for g, s in sp.values()))
        # 1. test population
        print('frozen test answers', len(uids_t), 'unique', len(set(uids_t)), 'split test', len(split_test),
              'missing from frozen', len(split_test - set(uids_t)), 'extra in frozen', len(set(uids_t) - split_test),
              'dev uids in frozen test', len(set(uids_t) & split_dev))
        print('frozen dev answers', len(uids_d), 'unique', len(set(uids_d)), '== split dev', set(uids_d) == split_dev,
              'dev/test frozen uid overlap', len(set(uids_d) & set(uids_t)))
        groups_t = np.array([sp[u][0] for u in uids_t]); groups_d = np.array([sp[u][0] for u in uids_d])
        print('test groups', len(set(groups_t)), 'dev groups', len(set(groups_d)), 'group overlap dev/test', len(set(groups_t) & set(groups_d)))
        gs = split_all['group_side']
        print('group_side consistent with answer side (test):', all(gs[g] == 'test' for g in groups_t),
              '(dev):', all(gs[g] == 'dev' for g in groups_d))
        # step counts from the STEPS file
        s_uids = S['uids'].astype(str); s_off = S['offsets']; ne = S['nonempty'].astype(bool)
        idx = {u: i for i, u in enumerate(s_uids)}
        assert len(idx) == len(s_uids)
        tot_len = np.array([s_off[idx[u] + 1] - s_off[idx[u]] for u in uids_t])
        ne_len = np.array([ne[s_off[idx[u]]:s_off[idx[u] + 1]].sum() for u in uids_t])
        print('steps: frozen', int(off[-1]), 'STEPS total for test uids', int(tot_len.sum()), 'nonempty', int(ne_len.sum()),
              'empty', int((tot_len - ne_len).sum()), 'answers with an empty step', int((tot_len != ne_len).sum()))
        print('STEPS file: answers', len(s_uids), 'steps', int(s_off[-1]), 'empty steps overall', int((~ne).sum()))
        frozen_len = np.diff(off)
        kept_len = ne_len if bench == 'processbench' else tot_len
        print('frozen per-answer length == STEPS kept length for all test answers:', bool(np.array_equal(frozen_len, kept_len)),
              'min length', int(frozen_len.min()))
        # labels exist
        if bench == 'processbench':
            have = [u in gold for u in uids_t]
            print('gold present', sum(have), '/', len(uids_t))
            g_n = np.array([gold[u]['n_steps'] for u in uids_t])
            print('gold n_steps == STEPS total length', int((g_n == tot_len).sum()), '/', len(uids_t),
                  '; gold n_steps sum', int(g_n.sum()))
            lab_orig = np.array([gold[u]['label'] for u in uids_t]); sub = np.array([gold[u]['subset'] for u in uids_t])
            print('subset from uid prefix agrees', int(sum(u.split('-')[0] == s for u, s in zip(uids_t, sub))), '/', len(uids_t))
            print('label range ok (−1 <= lab < n_steps)', int(((lab_orig >= -1) & (lab_orig < g_n)).sum()), '/', len(uids_t))
            # map gold to the local (nonempty) index, as the loader does
            lab = lab_orig.copy(); on_empty = 0; shifted = 0
            for j, u in enumerate(uids_t):
                if lab[j] >= 0:
                    a = s_off[idx[u]]; m = ne[a:a + tot_len[j]]
                    if not m[lab[j]]:
                        on_empty += 1
                    loc = int(m[:lab[j]].sum())
                    shifted += loc != lab[j]
                    lab[j] = loc
            print('gold on empty step', on_empty, '; gold index shifted by empty-step removal', shifted)
            # 2. evaluation pool
            err = lab >= 0
            for s in SUBSETS:
                print(f'  {s}: error {int(((sub == s) & err).sum())}, clean {int(((sub == s) & ~err).sum())}')
            print('  total error', int(err.sum()), 'clean', int((~err).sum()), 'enter F1', len(lab), '/', len(uids_t))
            # dev-text overlap
            q_t = {norm_ws(answers[u]['question']) for u in uids_t}
            q_d = {norm_ws(answers[u]['question']) for u in uids_d}
            ov = q_t & q_d
            n_ans_ov = sum(norm_ws(answers[u]['question']) in q_d for u in uids_t)
            print('question texts: test unique', len(q_t), 'dev unique', len(q_d), 'overlapping texts', len(ov),
                  'test answers with a dev text', n_ans_ov)
            # also: same text in two different groups (within test)
            tg = defaultdict(set)
            for u in uids_t:
                tg[norm_ws(answers[u]['question'])].add(sp[u][0])
            print('test texts mapped to >1 group', sum(len(v) > 1 for v in tg.values()))
            src_t = Counter(answers[u].get('source_id') for u in uids_t)
            # 3. metrics
            preds = {a: pred_first(T[a].astype(bool), off) for a in ARMS}
            # cross-check: no flagged empty step (all frozen steps are nonempty by construction)
            opened = {a: int((preds[a] >= 0).sum()) for a in ARMS}
            print('opened answers', opened)
            res = {a: pb_f1(preds[a], lab, sub) for a in ARMS}
            for a in ARMS:
                f, per = res[a]
                ex = int((err & (preds[a] == lab)).sum()); cl = int((~err & (preds[a] < 0)).sum())
                print(f'  {a}: F1 {f:.4f} exact {ex} clean {cl} | ' + ' '.join(f"{s}:{per[s]['F1']:.2f}(EA {per[s]['EA']:.2f} CA {per[s]['CA']:.2f})" for s in SUBSETS))
            for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                fa, pa = res[a]; fb, pbb = res[b]
                print(f'  DELTA {a} - {b}: overall {fa - fb:+.4f}; per subset ' + ' '.join(f"{s}:{pa[s]['F1'] - pbb[s]['F1']:+.2f}" for s in SUBSETS),
                      '; mean of per-subset deltas', round(np.mean([pa[s]['F1'] - pbb[s]['F1'] for s in SUBSETS]), 4))
                rescued = err & (preds[a] == lab) & (preds[b] != lab); lost = err & (preds[b] == lab) & (preds[a] != lab)
                cl_gain = ~err & (preds[a] < 0) & (preds[b] >= 0); cl_loss = ~err & (preds[b] < 0) & (preds[a] >= 0)
                print(f'    exact rescued {int(rescued.sum())} lost {int(lost.sum())}; clean gained {int(cl_gain.sum())} lost {int(cl_loss.sum())}')
                for s in SUBSETS:
                    m = sub == s
                    print(f'    {s}: rescued {int((rescued & m).sum())} lost {int((lost & m).sum())} clean+ {int((cl_gain & m).sum())} clean- {int((cl_loss & m).sum())}')
                # leave-one-subset-out: delta with that subset's F1 delta set to 0
                for s in SUBSETS:
                    rest = np.mean([pa[t]['F1'] - pbb[t]['F1'] if t != s else 0 for t in SUBSETS])
                    print(f'    delta if {s} contributed 0: {rest:+.3f}')
            # bootstrap
            u, gi, W = boot_weights(groups_t)
            print('bootstrap groups', len(u))
            for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                d = pb_boot(preds[a], lab, sub, gi, W) - pb_boot(preds[b], lab, sub, gi, W)
                print(f'  BOOT {a} - {b}: point {d[0]:+.4f} CI {ci(d)} share>0 {np.mean(d[1:] > 0):.3f}')
            # 3b halves
            hu = H['uids'].astype(str); half = H['half'].astype(bool)
            print('half uids == frozen order', bool(np.array_equal(hu, uids_t)), '; half sizes', int(half.sum()), int((~half).sum()))
            gh = defaultdict(set)
            for g, h in zip(groups_t, half):
                gh[g].add(bool(h))
            print('groups split across halves', sum(len(v) > 1 for v in gh.values()))
            for hv in (True, False):
                m = half == hv
                for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                    fa, pa = pb_f1(preds[a], lab, sub, m); fb, pbb = pb_f1(preds[b], lab, sub, m)
                    print(f'  half={hv} n={int(m.sum())} groups={len(set(groups_t[m]))} {a}-{b}: {fa - fb:+.3f} ' +
                          ' '.join(f"{s}:{pa[s]['F1'] - pbb[s]['F1']:+.2f}" for s in SUBSETS))
        else:
            have = [u in plab for u in uids_t]
            print('labels present', sum(have), '/', len(uids_t))
            l_n = np.array([plab[u]['n_steps'] for u in uids_t])
            print('labels n_steps == STEPS total length', int((l_n == tot_len).sum()), '/', len(uids_t), '; sum', int(l_n.sum()))
            cls = np.array([plab[u]['classification'] for u in uids_t]); cat = np.array([plab[u]['category'] for u in uids_t])
            err = np.zeros(off[-1], bool)
            bad_err = 0
            for j, u in enumerate(uids_t):
                es = plab[u]['error_steps']; n = off[j + 1] - off[j]
                bad_err += sum(1 for e in es if not (1 <= e <= n))
                err[off[j]:off[j + 1]] = np.isin(np.arange(1, n + 1), es)
            print('error_steps out of range', bad_err)
            ans_rep = np.repeat(np.arange(len(uids_t)), np.diff(off))
            is_ctrl = cls == 'correct'
            pool = ~is_ctrl[ans_rep]
            print('classification counts', dict(Counter(cls)))
            print("controls 'correct': answers", int(is_ctrl.sum()), 'steps', int((~pool).sum()),
                  '; error steps inside controls', int((err & ~pool).sum()))
            print('PRMScore pool: answers', int((~is_ctrl).sum()), 'steps', int(pool.sum()), 'of', int(off[-1]),
                  '; error steps in pool', int((err & pool).sum()), '; non-correct answers with no error step',
                  int(sum(1 for j in range(len(uids_t)) if not is_ctrl[j] and not err[off[j]:off[j + 1]].any())))
            emp = ~ne[np.concatenate([np.arange(s_off[idx[u]], s_off[idx[u] + 1]) for u in uids_t])]
            print('empty steps kept in pool', int((emp & pool).sum()), 'empty steps total', int(emp.sum()),
                  'error steps that are empty', int((emp & err).sum()))
            groups_steps = groups_t[ans_rep]
            # flagged counts per arm, all steps vs pool
            for a in ARMS:
                f = T[a].astype(bool)
                print(f'  {a}: flagged steps all {int(f.sum())}, in PRMScore pool {int((f & pool).sum())}, in controls {int((f & ~pool).sum())}')
            res = {a: prmscore(err, T[a].astype(bool), pool) for a in ARMS}
            for a in ARMS:
                print(f'  {a}: PRMScore {res[a][0]:.4f} tp/fp/tn/fn {res[a][1]}')
            for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                print(f'  DELTA {a} - {b}: {res[a][0] - res[b][0]:+.4f}')
                fa, fb = T[a].astype(bool), T[b].astype(bool)
                print(f'    steps changed in pool: {int(((fa != fb) & pool).sum())}; err steps newly flagged {int((fa & ~fb & err & pool).sum())}, '
                      f'err unflagged {int((~fa & fb & err & pool).sum())}, valid newly flagged {int((fa & ~fb & ~err & pool).sum())}, '
                      f'valid unflagged {int((~fa & fb & ~err & pool).sum())}')
                for c in sorted(set(cls) - {'correct'}):
                    m = pool & (cls[ans_rep] == c)
                    sa = prmscore(err, fa, m)[0]; sb = prmscore(err, fb, m)[0]
                    print(f'    {c:24s} answers {int(((cls == c)).sum()):4d} steps {int(m.sum()):6d}: {sb:.2f} -> {sa:.2f} ({sa - sb:+.3f}); '
                          f'changed steps {int(((fa != fb) & m).sum())}')
                for c in sorted(set(cat[~is_ctrl])):
                    m = pool & (cat[ans_rep] == c)
                    sa = prmscore(err, fa, m)[0]; sb = prmscore(err, fb, m)[0]
                    print(f'    category {c:14s} steps {int(m.sum()):6d}: {sb:.2f} -> {sa:.2f} ({sa - sb:+.3f})')
            u, gi, W = boot_weights(groups_t)
            print('bootstrap groups', len(u))
            for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                d = prm_boot(err, T[a].astype(bool), pool, off, gi, W) - prm_boot(err, T[b].astype(bool), pool, off, gi, W)
                print(f'  BOOT {a} - {b}: point {d[0]:+.4f} CI {ci(d)} share>0 {np.mean(d[1:] > 0):.3f}')
            hu = H['uids'].astype(str); half = H['half'].astype(bool)
            print('half uids == frozen order', bool(np.array_equal(hu, uids_t)), '; half sizes', int(half.sum()), int((~half).sum()))
            gh = defaultdict(set)
            for g, h in zip(groups_t, half):
                gh[g].add(bool(h))
            print('groups split across halves', sum(len(v) > 1 for v in gh.values()))
            for hv in (True, False):
                m = pool & (half[ans_rep] == hv)
                for a, b in (('corrected_global', 'syncal_frozen'), ('corrected_global', 'corrected_global_mean')):
                    sa = prmscore(err, T[a].astype(bool), m)[0]; sb = prmscore(err, T[b].astype(bool), m)[0]
                    print(f'  half={hv} answers={int((half == hv).sum())} groups={len(set(groups_t[half == hv]))} pool steps={int(m.sum())} {a}-{b}: {sa - sb:+.3f}')
            # source_idx overlap dev/test (paraphrase leakage proxy)
            src_t = {plab[u]['source_idx'] for u in uids_t}; src_d = {plab[u]['source_idx'] for u in uids_d}
            print('PRMB source_idx: test', len(src_t), 'dev', len(src_d), 'overlap', len(src_t & src_d))
    print(json.dumps(out['sha256'], indent=1))


if __name__ == '__main__':
    main()

"""Our methods in each competitor paper's own metrics (CPU, stored data, no inference, read-only on the repo).

Methods per PRM cell (PRMBench = R1, Socratic = R0, as in rigorous_recipe_v1):
  C10, C13      markov_stage3/run.py:carry(c, X, ab, 'C10' | 'GV'): rank + flags F0 (top-round(sum P) by rank, min 0)
  AUTO+GAP      S8.auto(N16, z(PRM)) score, GAP flags                (historical, as in group_gap_vote/run.py)
  TELE16+GAP    stored TELE_N16 score (telemetry-only L-SML), GAP     (historical, as in neighbor_readout_v1 'GAP')
  PRM native    the PRM's own rule (reward <= .5)                     (paper parity row)
  PRM+GAP       the PRM under the same GAP rule (better scale)        (rule control)
Parity (asserted): C10/C13 overall PRMScore vs orientation_c10 'C10_0' / group_gap_vote 'GV'; AUTO+GAP vs
group_gap_vote 'AUTO+GAP'; TELE16 vs neighbor_readout_v1 RESULTS.csv (GAP, reference); PRM native vs the stored
COMP_PRISM_T7 / STATUS tables; ARES/CROP/SLIDER protocol rows for PRM and TELE_N16 vs COMP_ARES / COMP_CROP_T6 /
COMP_SLIDER; E.category_scores vs the official evaluator's by-classification output.
python compute.py -> out/*.csv, out/RESULTS.json
"""
import csv
import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pc_common import *  # noqa: F401,F403
from pc_common import S3, W, E, S8, M, K, RR, WT, OUT

sys.path.insert(0, str(E.HERE))
import collection_competitors as CC  # noqa: E402

O = OUT / 'out'; O.mkdir(exist_ok=True)
REF10 = json.loads((RR / 'orientation_c10/RESULTS.json').read_text())
REF13 = json.loads((RR / 'group_gap_vote/RESULTS.json').read_text())
NR = {(r['benchmark'], r['prm'], r['arm']): float(r['official']) for r in csv.DictReader(open(WT / 'results/neighbor_readout_v1/RESULTS.csv'))
      if r['readout'] == 'GAP' and r['stage'] == 'reference'}
T = E.TABLES
rd = lambda n: list(csv.DictReader(open(T / n)))
METHODS = ['C10', 'C13', 'AUTO+GAP', 'TELE16+GAP', 'PRM native', 'PRM+GAP']
PAIRS = [('C10', 'AUTO+GAP'), ('C13', 'AUTO+GAP'), ('C10', 'TELE16+GAP'), ('C13', 'TELE16+GAP'), ('C13', 'C10'),
         ('C10', 'PRM native'), ('C13', 'PRM native'), ('C10', 'PRM+GAP'), ('C13', 'PRM+GAP')]
SOC = json.loads((WT / 'results/family_tail_external_v1/LITERATURE_CONTEXT.json').read_text())['socratic']
SOC_CATS = [(d['abbreviation'], d['file_suffix'], d['pattern']) for d in SOC['categories']]
PATTERNS = ['Transformation', 'Decomposition', 'Regather', 'Deduction', 'Integration', 'Verification']
PB_CATS = [k for k, _ in E.CATS]


def gate(name, got, ref, tol=1e-6):
    assert abs(got - ref) < tol, f'PARITY FAIL {name}: {got} vs {ref}'
    PAR.append(dict(check=name, got=float(got), ref=float(ref), diff=float(abs(got - ref))))


PAR = []


def prmb_cat(Cs, cl):
    """Official PRMBench per-class score from pooled counts [tp, fp, tn, fn] (positive = valid); MS = valid F1."""
    tp, fp, tn, fn = np.moveaxis(np.asarray(Cs, float), -1, 0)
    f1p = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=tp > 0)
    f1n = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tn), where=tn > 0)
    return 100 * f1p if cl == 'multi_solutions' else 50 * (f1p + f1n)


def cell(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off; n = np.diff(off)
    key = f'{bench}|{prm}|{rep}'; pb = bench == 'prmbench'; scale = 1. if pb else 100.
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    keep, err = c.keep.astype(bool), c.err.astype(bool)

    def st(score, F, native=False):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F, native) * ans_eval[:, None]

    meth = {}
    for nm, arm in (('C10', 'C10'), ('C13', 'GV')):
        r = S3.carry(c, X, ab, arm); meth[nm] = dict(score=r['rank'], F=r['F0'], native=False, P=r['P'])
    zp = E.answer_z(c.arms[K.prm_arm(c)], off)
    s_auto, _ = S8.auto(E.channels(c, 'N16'), zp)
    meth['AUTO+GAP'] = dict(score=s_auto, F=S8.gap_flags(c, s_auto), native=False)
    meth['TELE16+GAP'] = dict(score=c.arms['TELE_N16'], F=S8.gap_flags(c, c.arms['TELE_N16']), native=False)
    risk = (1. - c.extra['reward']) if pb else c.arms['PRMPROB']
    meth['PRM native'] = dict(score=risk, F=c.native_flag.astype(bool), native=True)
    bs = CC.best_scale(c)
    meth['PRM+GAP'] = dict(score=c.arms[bs], F=c.flags(bs, 'GAP').astype(bool), native=False, arm=bs)

    stt = {m: st(d['score'], d['F'], d['native']) for m, d in meth.items()}
    res = {}
    for m, d in meth.items():
        wa, C = stt[m]; F = d['F']
        o = dict(S8.point(c, stt[m]))
        o['prmscore'] = o.pop('gap_prmscore')
        rt = E.rates(C.sum(0)); o.update({k: rt[k] for k in ('TPR', 'TNR', 'FPR', 'FNR', 'Precision')})
        o['pooled_auroc'] = float(roc_auc_score(err[keep], d['score'][keep]))
        kf = np.add.reduceat((F & keep).astype(int), off[:-1]); tk = np.add.reduceat((err & keep).astype(int), off[:-1])
        o['mean_flags'] = float(kf.mean()); o['flags_over_errors'] = float(kf.sum() / tk.sum())
        if pb:
            cats = E.category_scores(c, F)
            tot, cls = E.official(c, F, d['native'])
            gate(f'{key} {m} official evaluator total', tot, o['prmscore'], 1e-6)
            for short, cl in E.CATS:
                if cl != 'multi_solutions':
                    gate(f'{key} {m} cat {short} official evaluator', cls[cl], cats[short], 1e-6)
            o['cat'] = cats
        else:
            cat = {}
            acat = np.asarray(c.cat)
            for ab_, suf, _ in SOC_CATS:
                mk = acat == suf
                cat[ab_] = 100 * float(E.official_from_counts(C[mk].sum(0), 'socratic'))
            for p in PATTERNS:
                sufs = [s for a_, s, pp in SOC_CATS if pp == p]
                mk = np.isin(acat, sufs)
                cat[f'{p} (pooled)'] = 100 * float(E.official_from_counts(C[mk].sum(0), 'socratic'))
                cat[f'{p} (mean)'] = float(np.mean([cat[a_] for a_, s, pp in SOC_CATS if pp == p]))
            o['cat'] = cat
        res[m] = o

    # ---- parity of the overall scores against stored results
    gate(f'{key} C10 vs orientation_c10 C10_0', res['C10']['prmscore'], REF10[key]['C10_0']['gap_prmscore'], 1e-9)
    gate(f'{key} C13 vs group_gap_vote GV', res['C13']['prmscore'], REF13[key]['GV']['gap_prmscore'], 1e-9)
    gate(f'{key} AUTO+GAP vs group_gap_vote', res['AUTO+GAP']['prmscore'], REF13[key]['AUTO+GAP']['gap_prmscore'], 1e-9)
    gate(f'{key} C13 within-AUC vs group_gap_vote', res['C13']['within_auc'], REF13[key]['GV']['within_auc'], 1e-9)
    gate(f'{key} TELE16 vs neighbor_readout_v1', res['TELE16+GAP']['prmscore'], NR[(bench, prm, 'TELE_N16')] * scale, 1e-6)
    if pb:
        t7 = {(r['prm'], r['row']): r for r in rd('COMP_PRISM_T7_CATEGORIES.csv')}
        gate(f'{key} PRM native vs COMP_PRISM_T7', res['PRM native']['prmscore'], float(t7[(prm, 'PRM native')]['Overall']), 1e-6)
        for k_ in PB_CATS:
            gate(f'{key} PRM native {k_} vs COMP_PRISM_T7', res['PRM native']['cat'][k_], float(t7[(prm, 'PRM native')][k_]), 1e-6)
            gate(f'{key} TELE16 {k_} vs COMP_PRISM_T7', res['TELE16+GAP']['cat'][k_], float(t7[(prm, 'TELE_N16 (GAP)')][k_]), 1e-6)
        gate(f'{key} PRM+GAP vs COMP_PRISM_T7', res['PRM+GAP']['prmscore'], float(t7[(prm, 'PRM same rule (GAP, better scale)')]['Overall']), 1e-6)
    else:
        nat = [float(r['native']) for r in rd('STATUS_MAIN.csv') if r['benchmark'] == 'socratic' and r['prm'] == prm and r['arm'] == 'PRM' and r['native']]
        gate(f'{key} PRM native vs STATUS_MAIN', res['PRM native']['prmscore'], nat[0], 1e-6)
        gp = [float(r['GAP']) for r in rd('STATUS_MAIN.csv') if r['benchmark'] == 'socratic' and r['prm'] == prm and r['arm'] == meth['PRM+GAP']['arm'] and r['GAP']]
        gate(f'{key} PRM+GAP vs STATUS_MAIN', res['PRM+GAP']['prmscore'], gp[0], 1e-6)

    # ---- paired bootstrap: overall PRMScore + within-AUC, and per category (PRMBench classes / Socratic subtypes)
    boots = {}
    if pb:
        amask = {short: (np.asarray(c.cls) == cl) for short, cl in E.CATS}
    else:
        acat = np.asarray(c.cat)
        amask = {a_: acat == s for a_, s, _ in SOC_CATS}
        for p in PATTERNS:
            amask[f'{p} (pooled)'] = np.isin(acat, [s for a_, s, pp in SOC_CATS if pp == p])
    for a, b in PAIRS:
        o = S8.boot(c, stt[a], stt[b], Wa)
        cats = {}
        for k_, mk in amask.items():
            Ca, Cb = stt[a][1] * mk[:, None], stt[b][1] * mk[:, None]
            if pb:
                cl = dict(E.CATS)[k_]; da = prmb_cat(Wa @ Ca, cl) - prmb_cat(Wa @ Cb, cl)
            else:
                da = 100 * (E.official_from_counts(Wa @ Ca, 'socratic') - E.official_from_counts(Wa @ Cb, 'socratic'))
            cats[k_] = dict(delta=float(da[0]), ci=[float(np.quantile(da[1:], .025)), float(np.quantile(da[1:], .975))])
        o['cat'] = cats
        boots[f'{a} - {b}'] = o
    for k_, v in boots.items():
        pa, pb_ = k_.split(' - ')
        gate(f'{key} boot point {k_}', v['official']['delta'], res[pa]['prmscore'] - res[pb_]['prmscore'], 1e-6)

    # ---- PRMBench: the other papers' protocols on the continuous scores
    proto = {}
    if pb:
        c.arms['C10'] = meth['C10']['score']; c.arms['C13'] = meth['C13']['score']; c.arms['AUTO'] = s_auto
        arms = ['PRM_native', 'C10', 'C13', 'AUTO', 'TELE_N16']
        proto['ARES'] = ares_rows(c, arms)
        proto['SLIDER'] = slider_rows(c, [bs, 'C10', 'C13', 'AUTO', 'TELE_N16'], meth)
        proto['PRISM_matched'] = prism_matched(c, [bs, 'C10', 'C13', 'AUTO', 'TELE_N16'])
        proto['CROP'] = crop_rows(c, arms)
        # parity of protocol rows for the historical arms
        ta = {(r['prm'], r['arm']): r for r in rd('COMP_ARES.csv') if r['prm'] != 'paper'}
        for r in proto['ARES']:
            if (prm, r['arm']) in ta:
                gate(f'{key} ARES {r["arm"]} vs COMP_ARES', r['macro_f1_oof'], float(ta[(prm, r['arm'])]['macro_f1_oof']), 1e-6)
        t6 = {(r['prm'], r['proxy']): r for r in rd('COMP_CROP_T6.csv')}
        for r in proto['CROP']:
            k2 = 'Direct PRM (1-reward)' if r['arm'] == 'PRM_native' else r['arm']
            if (prm, k2) in t6:
                gate(f'{key} CROP {r["arm"]} kept vs COMP_CROP_T6', r['kept_alpha05'], float(t6[(prm, k2)]['kept_mean']), 1e-6)
        ts = {(r['prm'], r['arm']): r for r in rd('COMP_SLIDER.csv') if r['prm'] != 'paper' and r.get('rule') == 'GAP'}
        for r in proto['SLIDER']:
            if (prm, r['arm']) in ts:
                gate(f'{key} SLIDER {r["arm"]} vs COMP_SLIDER', r['acc_balanced_threshold'], float(ts[(prm, r['arm'])]['all_steps__LR_balanced__acc']), 1e-6)
    return dict(methods=res, boot=boots, proto=proto, n_answers=int(len(c.ids)), n_steps_pool=int(keep.sum()))


# ------------------------------------------------------------------ protocols (copied from prm_view_selection_v1/stage2/competitors.py)
def ares_rows(c, arms):
    ans_ok = c.cls != 'correct'; groups = c.groups
    ug = np.unique(groups[ans_ok]); rng = np.random.default_rng(20261021); fold_of = dict(zip(rng.permutation(ug), np.arange(len(ug)) % 5))
    step_fold = np.repeat([fold_of.get(g, -1) for g in groups], np.diff(c.off)); out = []
    for arm in arms:
        v = CC.thr_score(c, arm); oof = np.zeros(len(v), bool); fs = []
        for k in range(5):
            trm = c.keep & (step_fold != k); tem = c.keep & (step_fold == k)
            ts = np.quantile(v[trm], np.linspace(0.01, 0.99, 99))
            best = max(ts, key=lambda t: E.official_from_counts(CC._counts(c, v >= t, trm), 'prmbench'))
            oof[tem] = v[tem] >= best; fs.append(float(E.official_from_counts(CC._counts(c, v >= best, tem), 'prmbench')))
        out.append(dict(arm=arm, macro_f1_oof=float(E.official_from_counts(CC._counts(c, oof, c.keep), 'prmbench')),
                        macro_f1_fold_sd=float(np.std(fs, ddof=1))))
    return out


def slider_rows(c, arms, meth):
    """SLIDER redundancy class: 1-D LR threshold readings (10 random 50/50 problem splits), plus the deployed label-free flags."""
    R = np.flatnonzero(c.cls == 'redundency'); sl = [slice(c.off[j], c.off[j + 1]) for j in R]; out = []
    keep = [np.arange(x.start, x.stop) for x in sl]; rows = np.concatenate(keep); y = c.err[rows].astype(bool)
    flag_of = {'C10': meth['C10']['F'], 'C13': meth['C13']['F'], 'AUTO': meth['AUTO+GAP']['F'], 'TELE_N16': meth['TELE16+GAP']['F'],
               meth['PRM+GAP']['arm']: meth['PRM+GAP']['F']}
    for arm in arms:
        s = c.arms[arm]; acc, bal = [], []
        for sd in range(10):
            perm = np.random.default_rng(sd).permutation(len(keep)); h = len(keep) // 2
            xh = np.concatenate([s[keep[k]] for k in perm[:h]])[:, None]; yh = np.concatenate([c.err[keep[k]] for k in perm[:h]])
            xt = np.concatenate([s[keep[k]] for k in perm[h:]])[:, None]; yt = np.concatenate([c.err[keep[k]] for k in perm[h:]])
            p = LogisticRegression(class_weight='balanced').fit(xh, yh).predict(xt).astype(bool)
            acc.append(100 * (p == yt).mean()); bal.append(50 * (p[yt].mean() + (~p[~yt]).mean()))
        f = flag_of[arm][rows]
        out.append(dict(arm=arm, acc_balanced_threshold=float(np.mean(acc)), bal_acc_LR=float(np.mean(bal)),
                        labelfree_acc=float(100 * (f == y).mean()), labelfree_bal_acc=float(50 * (f[y].mean() + (~f[~y]).mean())),
                        auroc=float(roc_auc_score(y, s[rows]))))
    return out


def prism_matched(c, arms):
    out = []
    for arm in arms:
        v = c.arms[arm] if arm == 'PRM_Q80_PROB' else c.arms['PRM_native'] if arm == 'PRM_Q80' else CC.thr_score(c, arm)
        ts = np.quantile(v[c.keep], np.linspace(0.6, 0.95, 701))
        best = min((abs(E.rates(CC._counts(c, v >= t, c.keep))['TPR'] - 87.30), t) for t in ts)[1]
        fm = v >= best; rm = E.rates(CC._counts(c, fm, c.keep))
        out.append(dict(arm=arm, matchedTPR_TPR=rm['TPR'], matchedTPR_FPR=rm['FPR'], matchedTPR_PRMScore=E.official(c, fm)[0]))
    return out


def crop_rows(c, arms):
    sub, J, sl, labels, has_err = CC.crop_subset(c)
    per = lambda v: [v[s] for s in sl]; risk1 = 1 - c.extra['reward']; fixed = np.linspace(0, 1, 101)
    res = {a: dict(kept=[], risk=[], auroc=[]) for a in arms}
    for seed in CC.SEEDS:
        tr, ca, te = CC.split_traces(has_err, seed)
        rows_tr = np.concatenate([np.arange(sl[k].start, sl[k].stop) for k in tr]); yte = np.concatenate([labels[k] for k in te])
        for a in arms:
            if a == 'PRM_native':
                sc, grid = per(risk1), fixed
            else:
                sc, grid = per(c.arms[a]), np.quantile(c.arms[a][rows_tr], np.linspace(0, 1, 201))
            res[a]['auroc'].append(roc_auc_score(yte, np.concatenate([sc[k] for k in te])))
            lam, _ = CC.crop_lambda(sc, labels, ca, grid, .05); Mm, Tn, cont = CC.crop_eval(sc, labels, te, lam)
            res[a]['kept'].append(100 * float(np.mean(Mm / np.maximum(Tn, 1)))); res[a]['risk'].append(100 * float(cont.mean()))
    return [dict(arm=a, kept_alpha05=float(np.mean(d['kept'])), kept_sd=float(np.std(d['kept'], ddof=1)),
                 risk_alpha05=float(np.mean(d['risk'])), auroc=float(np.mean(d['auroc']))) for a, d in res.items()]


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t = time.time(); out[f'{b}|{p}|{rep}'] = r = cell(b, p, rep)
        print(f'{b} {p} {rep} {time.time() - t:.0f}s', {m: round(v['prmscore'], 2) for m, v in r['methods'].items()}, flush=True)
    if len(sys.argv) == 1:
        (O / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))
        (O / 'PARITY.json').write_text(json.dumps(dict(n_checks=len(PAR), max_diff=max(x['diff'] for x in PAR), checks=PAR), indent=1))
    print(f'parity checks passed: {len(PAR)}, max diff {max(x["diff"] for x in PAR):.2e}')


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

"""Stage C: scores (PROTOCOL.md sections 3 and 5). Uses Stage B's cached s, g, folds and its psi / eta estimates.

    python stage1.py            -> RESULTS_stage1.json, stage1.log, cache/<cell>__stage1.npz
"""
import json
import time

import numpy as np

import cells as CL
import estimators as ES

HERE = CL.HERE; CACHE = HERE / 'cache'
PB, RX, E, AB, G0 = CL.PB, CL.RX, CL.E, CL.AB, CL.G0
PB_REF = json.loads((CL.WT / 'results/c4u_processbench_v1/RESULTS.json').read_text())['cells']
COUNT_ARMS = ['NC-HW', 'NC-CONF', 'A-EB', 'PRM-raw', 'CONST', 'A-SHUF', 'ORACLE']
PB_EXTRA = ['NC-HW gate + C4.U count']          # REVIEW_1 #9: separates the gate from the location
REFIT_DRAWS = 200
REFS = ['PRM native', 'C4.U (frozen)', 'Step 527 mixture']
CONTRASTS = [(a, 'C4.U (frozen)') for a in ('NC-HW', 'NC-CONF', 'A-EB', 'PRM-raw', 'CONST')] + \
            [('NC-HW', 'PRM native'), ('A-EB', 'PRM native'), ('NC-HW', 'CONST'), ('NC-HW', 'PRM-raw'), ('A-EB', 'A-SHUF')]
PAR = []


def gate(name, ok, detail=''):
    PAR.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    print(('PASS ' if ok else 'FAIL ') + name, detail, flush=True)
    assert ok, f'GATE FAIL {name} {detail}'


def refit_boot(c, ans_eval, off, V, g, s, h, hw, eb, rank, C_c4u, Wa, n):
    """REVIEW_1 #6: a bootstrap that re-estimates psi, eta (HW, warm start, weighted counts) in every draw and
    recomputes q, k and the flags of NC-HW and A-EB (s, g and K^ held fixed). REFIT_DRAWS draws = rows 1.. of the
    same E.boot_weights matrix. Returns arm - C4.U PRMScore / official deltas with 95% intervals."""
    scale = 1. if c.bench == 'prmbench' else 100.; r_V = V.mean(); D = s > np.quantile(s, 1 - r_V)
    off_c = lambda F: E.counts_by_answer(c, F, False) * ans_eval[:, None]
    d = {'NC-HW': [], 'A-EB': []}
    for j in range(0, REFIT_DRAWS + 1):                                   # row 0 = unit weights = the point estimate
        wa = Wa[j]; x = hw if j == 0 else ES.hui_walter(V, D, h, w=np.repeat(wa, n), init=hw)   # row 0 = the stored point fit
        pi, q = ES.step_posterior(g, V, x['psi'], x['eta'])
        J = x['psi'] + x['eta'] - 1; m = np.add.reduceat(V.astype(float), off[:-1])
        Kt = (m - (1 - x['eta']) * n) / J
        st2 = np.add.reduceat(pi * x['psi'] * (1 - x['psi']) + (1 - pi) * x['eta'] * (1 - x['eta']), off[:-1]) / J ** 2
        s2 = max(1e-3, float(np.mean((Kt - eb['K_hat']) ** 2) - np.mean(st2)))
        Ks = (Kt / st2 + eb['K_hat'] / s2) / (1 / st2 + 1 / s2)
        base = scale * E.official_from_counts(wa @ C_c4u, c.bench)
        for arm, k in (('NC-HW', ES.count_from_q(q, off)), ('A-EB', ES.round_count(Ks, off))):
            d[arm].append(scale * E.official_from_counts(wa @ off_c(ES.topk_flags(rank, off, k)), c.bench) - base)
    return {f'{a} - C4.U (frozen)': dict(point=float(v[0]), ci_low=float(np.quantile(v[1:], .025)), ci_high=float(np.quantile(v[1:], .975)),
                                         draws=len(v) - 1) for a, v in d.items()}


def count_arms(bench, C, s0):
    """The count arms that need Stage B estimates (PROTOCOL section 3)."""
    off, V = C['off'], C['V']; n = np.diff(off)
    z = np.load(CACHE / f"{bench}__{C['prm']}.npz"); g, fold = z['g'], z['fold']
    hw, cf = s0['HW'], s0['CONF']
    pi_hw, q_hw = ES.step_posterior(g, V, hw['psi'], hw['eta'])
    _, q_cf = ES.step_posterior(g, V, cf['psi'], cf['eta'])
    Z = ES.answer_features(C['X'], off)
    eb = ES.eb_count(V, off, pi_hw, hw['psi'], hw['eta'], Z, fold)
    ebs = ES.eb_count(V, off, pi_hw, hw['psi'], hw['eta'], Z, fold, shuffle_seed=0)
    K = {'NC-HW': ES.count_from_q(q_hw, off), 'NC-CONF': ES.count_from_q(q_cf, off), 'A-EB': eb['k'],
         'PRM-raw': np.add.reduceat(V.astype(int), off[:-1]), 'A-SHUF': ebs['k'],
         'CONST': ES.round_count(np.full(len(n), hw['b'] * n.mean()), off)}
    return K, g, z, hw, cf, eb


def true_counts(bench, ev, off):
    """True errors per answer on scored steps (PRMBench / Hard2Verify); None for ProcessBench."""
    if bench == 'processbench':
        return None
    c = ev['c']; keep = np.ones(off[-1], bool) if ev['wk'] is None else np.asarray(ev['wk'], bool)
    keep &= np.asarray(c.keep, bool)
    return np.add.reduceat((np.asarray(c.err, bool) & keep).astype(int), off[:-1]), keep


def true_rates(bench, C):
    """True psi, eta, b of the PRM vote (truth check, figure 09).
    'all' (used by the check, REVIEW_2 #2): every step with a label, the same step set HW is fitted on.
    'registered' (PROTOCOL as first written): scored (keep) steps of evaluated answers.
    ProcessBench: labelled steps only (before the first error = correct, the first error = erroneous, later steps
    unlabelled); its psi is the first-error psi, so the ProcessBench check is indicative only (REVIEW_2 #6)."""
    off, V, ev = C['off'], C['V'], C['ev']
    rate = lambda Y, Vm: dict(psi=float(Vm[Y].mean()), eta=float((~Vm[~Y]).mean()), b=float(Y.mean()), n_labelled=int(len(Y)))
    if bench == 'processbench':
        lab = ev['D']['labels']; a = ES.answer_of_step(off); pos = np.arange(off[-1]) - off[a]
        L = np.where(lab[a] == -1, 0, np.where(pos < lab[a], 0, np.where(pos == lab[a], 1, -1)))
        m = L >= 0; r = rate(L[m] == 1, V[m]); return dict(all=r, registered=r)
    c = ev['c']; err = np.asarray(c.err, bool); keep = np.asarray(c.keep, bool)
    em = keep & np.repeat(np.asarray(ev['ans_eval'], bool), np.diff(off))
    return dict(all=rate(err, V), registered=rate(err[em], V[em]))


def run_cell(bench, prm, S0):
    t0 = time.time(); key = f'{bench}|{prm}'
    C = CL.load(bench, prm); ev, off, p, V, rank = C['ev'], C['off'], C['p'], C['V'], C['rank']
    s0 = S0['cells'][key]; out = dict(stage0_status=s0['status']); n = np.diff(off)
    est = 'HW' in s0                                         # REVIEW_2 #7: reference rows and parity run for every cell
    if not est:
        out['not_estimable'] = 'not estimable under the frozen confidence cutoff: ' + s0.get('reason', '')
    K, c4 = {}, C['c4u']
    if est:
        K, g, z, hw, cf, eb = count_arms(bench, C, s0)
    tc = true_counts(bench, ev, off)
    if est and bench == 'processbench':
        D = ev['D']; kc = np.maximum(1, np.add.reduceat(c4['flags'].astype(int), off[:-1]))
        K['ORACLE'] = np.where(D['labels'] != -1, kc, 0)
        K['NC-HW gate + C4.U count'] = np.where(K['NC-HW'] == 0, 0, kc)
    elif est:
        K['ORACLE'] = tc[0]
    F = {a: ES.topk_flags(rank, off, K[a]) for a in K}
    arms_here = [a for a in COUNT_ARMS if a in K]
    pairs = [(a, b) for a, b in CONTRASTS if a in K and (b in K or b in REFS)]
    mix_q, mix_fit = AB.em(p, ev['X'][:, 2:])
    res, boot_score = {}, {}
    if bench == 'processbench':
        D = ev['D']; P = {a: PB.preds_from_flags(off, F[a]) for a in F}
        P['PRM native'] = PB.preds_from_flags(off, D['native']); P['C4.U (frozen)'] = PB.preds_from_flags(off, c4['flags'])
        P['Step 527 mixture'] = PB.first_above(off, mix_q, .5)
        ref = PB_REF[prm]['rules']
        gate(f'{key} PRM native F1 == Step 521', abs(PB.metrics(D, P['PRM native'])['avg_f1'] - ref['PRM | native (reward < .5)']['avg_f1']) < 1e-9)
        gate(f'{key} C4.U own-count F1 == Step 521', abs(PB.metrics(D, P['C4.U (frozen)'])['avg_f1'] - ref['GSP | own count (frozen flags)']['avg_f1']) < 1e-9)
        lab = D['labels']; e = lab != -1
        for a, pr in P.items():
            m = PB.metrics(D, pr)
            m.update(early=float(100 * np.mean((pr[e] < lab[e]) & (pr[e] >= 0))), exact=float(100 * np.mean(pr[e] == lab[e])),
                     late=float(100 * np.mean(pr[e] > lab[e])), said_no_error_on_erroneous=float(100 * np.mean(pr[e] == -1)),
                     no_error_share=float(100 * np.mean(pr == -1)))
            m['score'] = m['avg_f1']; res[a] = m
        groups = PB.clusters(D['uids'])
        extra = [('NC-HW gate + C4.U count', 'PRM native'), ('NC-HW gate + C4.U count', 'C4.U (frozen)')] if est else []
        out['bootstrap'] = PB.boot(D, groups, P, pairs + extra + [('Step 527 mixture', 'PRM native')])
        if est:
            rng = np.random.default_rng(PB.SEED); W = PB.PM.clustered_counts(D['subsets'], groups, rng, PB.DRAWS)
            f = PB.EP.avg_f1_counts(W, lab, P['NC-HW'], D['subsets']); boot_score = dict(lo=float(np.quantile(f, .025)), hi=float(np.quantile(f, .975)))
        out['truth'] = dict(no_error_share=float(100 * np.mean(~e)))
        arrays = {f'k__{a}': K[a] for a in K} | {f'pred__{a}': v for a, v in P.items()} | {'labels': D['labels']}
    else:
        c, ans_eval, wk = ev['c'], np.asarray(ev['ans_eval'], bool), ev['wk']
        d = {a: dict(score=rank, F=F[a], native=False) for a in arms_here}
        d['PRM native'] = dict(score=p, F=np.asarray(c.native_flag, bool), native=True)
        d['C4.U (frozen)'] = dict(score=rank, F=c4['flags'].astype(bool), native=False)
        d['Step 527 mixture'] = dict(score=mix_q, F=mix_q > .5, native=False)
        stt = {a: RX.stats(c, ans_eval, wk, x) for a, x in d.items()}
        fx = G0.FIXED[f'{key}|R1']['methods']; FE = {}
        for a, x in d.items():
            m = RX.row_metrics(c, ans_eval, x, stt[a])
            if bench == 'prmbench':
                m['cat'], _ = RX.categories(c, x['F'], stt[a][1], x['native'], f'{key}|R1', a)
            keep = tc[1]; fe = np.add.reduceat((x['F'] & keep).astype(int), off[:-1]); FE[a] = fe
            m.update(count_mae=float(np.abs(fe - tc[0])[ans_eval].mean()), mean_flags_scored=float(fe[ans_eval].mean()),
                     no_flag_share=float(100 * np.mean(fe[ans_eval] == 0)), score=m['official'])
            res[a] = m
        gate(f'{key} C4.U official == FIXED.json', abs(res['C4.U (frozen)']['official'] - fx['C4.U']['official']) < 1e-9)
        gate(f'{key} PRM native official == FIXED.json', abs(res['PRM native']['official'] - fx['PRM native']['official']) < 1e-9)
        Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
        out['bootstrap'] = []
        for a, b in pairs + [('Step 527 mixture', 'PRM native')]:
            o = RX.S8.boot(c, stt[a], stt[b], Wa)
            gate(f'{key} boot point {a} - {b}', abs(o['official']['delta'] - (res[a]['official'] - res[b]['official'])) < 1e-6)
            out['bootstrap'].append(dict(contrast=f'{a} - {b}', delta=o['official']['delta'], ci_low=o['official']['ci'][0], ci_high=o['official']['ci'][1]))
        if est:
            rb = refit_boot(c, ans_eval, off, V, g, z['s'], z['h'], hw, eb, rank, stt['C4.U (frozen)'][1], Wa, n)
            for a in ('NC-HW', 'A-EB'):                          # REVIEW_2 minor: unit weights reproduce the point contrast
                gate(f'{key} refit boot row 0 == point {a} - C4.U', abs(rb[f'{a} - C4.U (frozen)']['point'] - (res[a]['official'] - res['C4.U (frozen)']['official'])) < 1e-6)
            out['refit_bootstrap'] = rb
            sc = (1. if bench == 'prmbench' else 100.) * E.official_from_counts(Wa @ stt['NC-HW'][1], c.bench)
            boot_score = dict(lo=float(np.quantile(sc[1:], .025)), hi=float(np.quantile(sc[1:], .975)))
        out['truth'] = dict(no_flag_share=float(100 * np.mean(tc[0][ans_eval] == 0)), mean_errors=float(tc[0][ans_eval].mean()))
        arrays = {f'k__{a}': K[a] for a in K} | {f'fe__{a}': v for a, v in FE.items()} | {'true_count': tc[0], 'ans_eval': ans_eval, 'n_scored': np.add.reduceat(tc[1].astype(int), off[:-1])}
    np.savez_compressed(CACHE / f'{bench}__{prm}__stage1.npz', **arrays)
    tr = true_rates(bench, C); out.update(rows=res, true_rates=tr, c4u_prevalence=float(c4['prevalence']),
                                          mixture_fit={k: mix_fit[k] for k in ('iters', 'mean_q', 'llr_sd')})
    if est:
        ta = tr['all']
        vb = abs(hw['b'] - ta['b']) <= .03 if bench != 'processbench' else True    # ProcessBench: labelled-step b is not the cell b
        out['validity'] = dict(ok=bool(vb and abs(hw['psi'] - ta['psi']) <= .10), b_err=hw['b'] - ta['b'], psi_err=hw['psi'] - ta['psi'],
                               eta_err=hw['eta'] - ta['eta'], conf_b_err=cf['b'] - ta['b'], conf_psi_err=cf['psi'] - ta['psi'],
                               b_err_registered=hw['b'] - tr['registered']['b'], psi_err_registered=hw['psi'] - tr['registered']['psi'],
                               # REVIEW_2 #1 discriminator, declared before this run: psi_HW < psi_true points to a position
                               # effect in the telemetry vote; psi_HW > psi_true points to PRM / telemetry dependence
                               discriminator='psi_HW below truth: position effect' if hw['psi'] < ta['psi'] else 'psi_HW above truth: dependence',
                               hw_boundary=bool(min(hw['psi'], hw['eta'], hw['psi_T'], hw['eta_T']) < 1e-4 or max(hw['psi'], hw['eta'], hw['psi_T'], hw['eta_T']) > 1 - 1e-4))
        out.update(nc_hw_score_ci=boot_score, eb=dict(s_hat2=eb['s_hat2'], mean_s_tilde2=float(eb['s_tilde2'].mean()),
                                                         corr_K_hat_K_tilde=float(np.corrcoef(eb['K_hat'], eb['K_tilde'])[0, 1])),
                   mean_k={a: float(K[a].mean()) for a in K})
    out['seconds'] = time.time() - t0
    print(key, f"{out['seconds']:.0f}s", s0['status'], {a: round(res[a]['score'], 2) for a in res}, out.get('validity', {}).get('discriminator'), flush=True)
    return out, arrays


def adoption(R):
    """PROTOCOL.md section 5 (as amended after REVIEW_1): PRMBench, metric = official PRMScore, interval = the refit
    bootstrap. A cell counts toward "3 of 4" only if it passed Stage B AND the truth validity check
    (|b_hat - b_true| <= .03 and |psi_hat - psi_true| <= .10, HW estimates); a failed cell counts as not passing.
    "Beats CONST / A-SHUF" = point estimate. If both arms pass, NC-HW (primary) is reported as the result."""
    out = {}
    for arm in ('NC-HW', 'A-EB'):
        per = {}
        for p in CL.PRMS:
            c = R['cells'].get(f'prmbench|{p}') or {}
            if c.get('stage0_status') != 'PASS' or 'rows' not in c:
                per[p] = dict(eligible=False, why='Stage B failed'); continue
            v = c['validity']
            if not v['ok']:
                per[p] = dict(eligible=False, why='truth validity check failed', **v); continue
            ci = c['refit_bootstrap'][f'{arm} - C4.U (frozen)']; rw = c['rows']
            per[p] = dict(eligible=True, delta=rw[arm]['official'] - rw['C4.U (frozen)']['official'], ci_low=ci['ci_low'], ci_high=ci['ci_high'],
                          beats_const=rw[arm]['official'] > rw['CONST']['official'],
                          beats_shuf=(rw[arm]['official'] > rw['A-SHUF']['official']) if arm == 'A-EB' else True)
        el = [v for v in per.values() if v['eligible']]
        up = sum(v['ci_low'] > 0 for v in el); down = sum(v['ci_high'] < 0 for v in el)
        cst = sum(v['beats_const'] for v in el); shf = sum(v['beats_shuf'] for v in el)
        out[arm] = dict(per_prm=per, sig_above_c4u=up, sig_below_c4u=down, beats_const=cst, beats_shuf=shf,
                        adopted=bool(up >= 3 and down == 0 and cst >= 3 and shf >= 3))
    return out


def main():
    S0 = json.loads((HERE / 'RESULTS_stage0.json').read_text())
    R = {'note': 'Stage C scores. Development evidence (all cells inspected before).', 'cells': {}}
    for b in CL.BENCHES:
        for p in CL.PRMS:
            R['cells'][f'{b}|{p}'], _ = run_cell(b, p, S0)
    R['adoption'] = adoption(R); R['parity'] = PAR
    (HERE / 'RESULTS_stage1.json').write_text(json.dumps(R, indent=1, default=float))
    print('ADOPTION', json.dumps(R['adoption'], default=float))
    print('DONE', sum(x['ok'] for x in PAR), 'of', len(PAR), 'gates pass')


if __name__ == '__main__':
    main()

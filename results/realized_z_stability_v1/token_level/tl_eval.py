"""Evaluate token-level variants with the agent_feature_fix harness (final_eval.py + pb_f1_gates.py metrics).

    python tl_eval.py screen   -> dev only, all screened variants, SCREEN_DEV.json
    python tl_eval.py final    -> frozen candidates (FROZEN below, declared after the dev screen) on dev AND test,
                                  FINAL_EVAL.json. Tables fit on the scored side's unlabeled tokens (as T1), plus
                                  '/devtab' rows for test with all tables fit on DEV tokens.
Per feature: (a) position x length stratified AUC raw / R0 scale, (b) within-answer AUC. Fused: R0 -> L-SML -> GAP,
PRMScore (PRMB) / macro SLA + avg F1 under none / oracle / true-pi gates (PB). Paired clustered bootstrap (2000)
deltas vs base and vs T1."""
import json, sys, time
import numpy as np
from tl_common import *  # noqa

SCREEN = ['a_pos', 'a_pos_despike', 'a_tf', 'rz_nodespike', 'b_med', 'b_skip16', 'b_med_step', 'b_rpos',
          'c_b_med', 'c_b_skip16', 'c_b_med_step']
FROZEN = None   # filled in after the dev screen (see REPORT.md); set by main() from FROZEN.json


def evaluate(D, bench, side, names, fit_side=None, t1_variants=True):
    d = D[bench, side]; P, e, rows = d['P'], d['edges'], d['rows']; t = D[bench, 't']
    fit_tok = d['tokmask'] if fit_side is None else D[bench, fit_side]['tokmask']
    V = variants(t, fit_tok, [n for n in names if n not in ('base', 'T1')])
    arms = {'base': ({}, False), 'T1': ({}, True)}
    for n in V:
        arms[n] = (feat_rows(V[n], rows), False)
        if t1_variants: arms[n + '+T1'] = (feat_rows(V[n], rows), True)
    bt = S.Boot(P.group); fw = first_wrong(P); m_ = strata(P, fw, e); res, cell = {}, {}
    pi = float(np.mean(P.lab >= 0)) if bench == 'processbench' else None
    for nm, (cols, t1) in arms.items():
        raw = build_raw(P, cols, t1); X = L.r0_cols(raw, P.act, P.off)
        ev, s, f, _ = S.step_eval(P, raw); r = {}
        r['feat'] = {ft: dict(a_raw=float(sauc(raw[:, COL[ft]], *m_)), a_R0=float(sauc(X[:, COL[ft]], *m_)),
                              b=within_auc(raw[:, COL[ft]], P.off, fw)) for ft in FEAT}
        r['fused_wauc'] = within_auc(s, P.off, fw); r['lsml_K'] = ev['lsml']['K']
        if bench == 'prmbench':
            res[nm] = {'PRMScore': RA.score_flags(P, f, bt.W, bt.gi)['_boot']['PRMScore']}
        else:
            pred = L.pb_predict(f, P.off); amax = np.maximum.reduceat(s, P.off[:-1]); thr = np.quantile(amax, 1 - pi)
            gates = {'none': pred, 'oracle': np.where(P.lab >= 0, pred, -1), 'true_pi': np.where(amax >= thr, pred, -1)}
            gb = {g: RA.pb_boot(P, p, bt.W, bt.gi) for g, p in gates.items()}
            res[nm] = {'SLA': gb['none']['SLA'], 'F1_oracle': gb['oracle']['F1'], 'F1_true_pi': gb['true_pi']['F1']}
            er = P.lab >= 0
            r['pb_pred'] = dict(early=100 * float(np.mean(pred[er] < P.lab[er])), exact=100 * float(np.mean(pred[er] == P.lab[er])),
                                late=100 * float(np.mean(pred[er] > P.lab[er])), at_step0=100 * float(np.mean(pred[er] == 0)))
        cell[nm] = r
    for nm in arms:
        cell[nm]['metrics'] = {}
        for mm, v in res[nm].items():
            q = dict(point=float(v[0]))
            for ref in ('base', 'T1'):
                dd = v - res[ref][mm]
                q['d_' + ref] = float(dd[0]); q['ci_' + ref] = [float(np.quantile(dd[1:], .025)), float(np.quantile(dd[1:], .975))]
            cell[nm]['metrics'][mm] = q
    return cell


def show(tag, cell):
    for nm, r in cell.items():
        ms = ' '.join(f"{k}={v['point']:.2f}(b{v['d_base']:+.2f}[{v['ci_base'][0]:+.2f},{v['ci_base'][1]:+.2f}] "
                      f"T1{v['d_T1']:+.2f}[{v['ci_T1'][0]:+.2f},{v['ci_T1'][1]:+.2f}])" for k, v in r['metrics'].items())
        fs = ' '.join(f"{k}:{v['a_raw']:.3f}/{v['a_R0']:.3f}/{v['b']:.3f}" for k, v in r['feat'].items())
        print(f'{tag} {nm:22s} {ms} fw={r["fused_wauc"]:.4f} K={r["lsml_K"]} {fs}', flush=True)


def main(mode, benches=('processbench', 'prmbench')):
    t0 = time.perf_counter(); D = load(benches); print('loaded', round(time.perf_counter() - t0, 1), flush=True); out = {}
    if mode == 'screen':
        for bench in benches:
            c = evaluate(D, bench, 'dev', SCREEN); out[f'{bench}/dev'] = c; show(f'{bench}/dev', c)
        json.dump(out, open(HERE / f'SCREEN_DEV_{"_".join(benches)}.json', 'w'), indent=1)
    else:
        frozen = json.load(open(HERE / 'FROZEN.json'))['candidates']
        for bench in ('processbench', 'prmbench'):
            for side in ('dev', 'test'):
                c = evaluate(D, bench, side, frozen); out[f'{bench}/{side}'] = c; show(f'{bench}/{side}', c)
            c = evaluate(D, bench, 'test', frozen, fit_side='dev'); out[f'{bench}/test/devtab'] = c; show(f'{bench}/test/devtab', c)
        json.dump(out, open(HERE / 'FINAL_EVAL.json', 'w'), indent=1)
    print('seconds', round(time.perf_counter() - t0, 1))


if __name__ == '__main__':
    main(sys.argv[1], tuple(sys.argv[2:]) or ('processbench', 'prmbench'))

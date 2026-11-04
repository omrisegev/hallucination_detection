"""Stage 1, representation ladder (plan: docs/experiments/RIGOROUS_RECIPE_PLAN_2026-11-04_HE.md).

R0  locked recipe: [zp (answer-z), raw PRM p (global std), 16 answer-z channels]; PRM votes GAP(zp) + p>.5.
R1  transform only: the channels become the global rank->normal of the raw value, still answer-z (isolates R2's map).
R2  answer-centering + ONE global SD per view, instead of the answer z-score (channels: global rank->normal of the
    raw value first, a fixed monotone map; PRM: logit(1-r)). The raw PRM p view is kept, as in R0.
R3  R2 with a single PRM view (centered logit); its vote is the PRM's own p > .5.
Count stage unchanged in every rung: GAP votes on the telemetry views, unweighted group vote, spectral_binary
anchored on the PRM group, k = max(1, round(sum posterior)), top-k by the rung's L-SML score.
No gate: results are reported for judgement.   python run.py [prm ...]  -> RESULTS.json, run.log
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rr_common as C  # noqa: E402

E, S8, M = C.E, C.S8, C.M
REPS = 20


def build(cell, rung):
    if rung == 'R0':
        X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), cell.Z])
        return X, {1: cell.rawp > .5}
    if rung == 'R1':                       # transform only: global rank->normal channels, still answer-z
        X = np.column_stack([cell.zp, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), E.answer_z_cols(cell.G16, cell.off)
                             if hasattr(E, 'answer_z_cols') else np.column_stack([E.answer_z(cell.G16[:, j], cell.off) for j in range(16)])])
        return X, {1: cell.rawp > .5}
    Gc = C.center_channels(cell)
    pv = C.center_global(cell.logit, cell.off)
    if rung == 'R2':
        X = np.column_stack([pv, (cell.rawp - cell.rawp.mean()) / cell.rawp.std(), Gc])
        return X, {1: cell.rawp > .5}
    if rung == 'R3':
        return np.column_stack([pv, Gc]), {0: cell.rawp > .5}
    raise ValueError(rung)


def run_rung(cell, rung):
    X, absolute = build(cell, rung)
    s, g, d = C.lsml(X, X[:, 0])
    V = C.votes(cell, X, s, absolute)
    VG, groups, ag = C.group_votes(V, g)
    F_count, p, prev = C.spectral_count(cell, VG, ag, s)
    F_gap = S8.gap_flags(cell.c, s)
    sizes = np.bincount(g[g >= 0])
    even_ties = {int(k): float((V[:, g == k].mean(1) == 0).mean()) for k in groups if sizes[k] % 2 == 0}
    diag = dict(
        K=int(d['K']), groups=g.tolist(), group_sizes=sizes.tolist(), even_group_tie_rate=even_ties,
        rank1_offblock_resid=C.rank1_offblock(X, g),
        k_stability=C.k_stability(cell, X, g, REPS),
        prev_spectral=prev, prev_dsem=C.dsem_prev(VG, ag),
        q_curve=C.q_curve(cell, X, s, g, absolute),
        lag_votes=C.lag_profile(cell, VG),
        label_prm_view_err_mean_by_answer_errfrac=C.label_cond_mean_by_answer_errfrac(cell, X[:, 0]),
    )
    return dict(score=s, F={f'{rung}_COUNT': F_count, f'{rung}_GAP': F_gap}, diag=diag)


def run(prm):
    cell = C.Cell(prm); c = cell.c
    s_auto, _ = S8.auto(cell.Z, cell.zp)
    S1_ref = C.S1.S8_REF[('prmbench', prm)]['gap_prmscore']
    C.S1.gate(f'prmbench {prm} AUTO', S8.point(c, S8.stats(c, s_auto, cell.ans_eval))['gap_prmscore'], S1_ref)
    F = {'AUTO+GAP': S8.gap_flags(c, s_auto)}; score = {'AUTO+GAP': s_auto}; diag = {}
    for rung in ('R0', 'R1', 'R2', 'R3'):
        r = run_rung(cell, rung); diag[rung] = r['diag']
        for a, f in r['F'].items():
            F[a] = f; score[a] = r['score']
    st = {a: C.stats(cell, score[a], f) for a, f in F.items()}
    W, inv, _ = E.boot_weights(c); Wa = W[:, inv]
    out = {a: C.point(cell, st[a], f) for a, f in F.items()}
    contrasts = [('R0_COUNT', 'AUTO+GAP'), ('R1_COUNT', 'R0_COUNT'), ('R2_COUNT', 'R1_COUNT'), ('R2_COUNT', 'R0_COUNT'), ('R3_COUNT', 'R2_COUNT'), ('R3_COUNT', 'R0_COUNT'),
                 ('R2_COUNT', 'AUTO+GAP'), ('R3_COUNT', 'AUTO+GAP'), ('R2_GAP', 'R0_GAP'), ('R3_GAP', 'R0_GAP')]
    for a, b in contrasts:
        out[a][f'minus_{b}'] = S8.boot(c, st[a], st[b], Wa)
    r0 = out['R0_COUNT']['gap_prmscore']
    ref = json.loads((C.ROOT / 'results/auto18_spectral_v1/RESULTS.json').read_text())[f'prmbench|{prm}']['SPEC18G']['gap_prmscore']
    out['_parity_R0_vs_recipe'] = dict(R0=r0, recipe=ref, ok=bool(abs(r0 - ref) < 1e-6))
    out['_diag'] = diag
    out['_truth_label_diag'] = C.label_truth(cell)
    out['_truth_label_diag']['lag_labels'] = C.lag_profile(cell, cell.err.astype(float)[:, None])
    return out


def main():
    prms = sys.argv[1:] or list(M.PRMS)
    res = {}
    for p in prms:
        t = time.time(); r = res[p] = run(p)
        print(p, f'{time.time() - t:.0f}s', 'parity', r['_parity_R0_vs_recipe'], 'truth', r['_truth_label_diag'], flush=True)
        for a, o in r.items():
            if a.startswith('_'):
                continue
            print(f"   {a:9s} {o['gap_prmscore']:.2f} wAUC {o['within_auc']:.3f} fl/err {o['flags_over_errors']:.2f}"
                  + ''.join(f"  -{k[6:]} {o[k]['official']['delta']:+.2f}{np.round(o[k]['official']['ci'], 2)}"
                            for k in o if k.startswith('minus_')), flush=True)
        for rung, d in r['_diag'].items():
            ks = d['k_stability']
            print(f"   [{rung}] K {d['K']} sizes {d['group_sizes']} rank1-resid {d['rank1_offblock_resid']:.3f} "
                  f"bootK {sorted(set(ks['boot_K']))} ARI med {ks['ari_median']:.2f} min {ks['ari_min']:.2f} "
                  f"prev spec {d['prev_spectral']:.3f} dsem {d['prev_dsem']:.3f} q {[(q, round(v, 3)) for q, v in d['q_curve']]} "
                  f"lag {np.round(d['lag_votes'], 3).tolist()} [label] PRM-view err-mean {np.round(d['label_prm_view_err_mean_by_answer_errfrac'], 2).tolist()} "
                  f"ties {d['even_group_tie_rate']}", flush=True)
    if len(prms) == len(M.PRMS):
        (HERE / 'RESULTS.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

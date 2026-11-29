"""Frozen candidates (chosen on synthetic V6-V8 dev + real dev; see REPORT.md) scored on real dev AND test, once.
Per feature: (a) stratified AUC on the raw scale and on the fusion-input (R0) scale, (b) within-answer AUC.
Fused (c): method of record R0 -> L-SML (pool) -> GAP, PRMScore / PB macro SLA, paired clustered bootstrap (2000) vs base."""
from common import *
import transforms as T
D = load_all()
FEAT = ('cs', 'rz', 'rd'); COL = {'cs': CS, 'rz': RZ, 'rd': RD}


def candidates(P, Pdev=None):
    B = T.base(P); pc = {f: T.pos_center(B[f], P) for f in FEAT}
    avg = T.az(B['rz'], P.off) + T.az(T.rz_rec(P), P.off)
    C = {'base': {}, 'T1_poscenter_3': dict(pc), 'T2_poscenter_cs_rd': {f: pc[f] for f in ('cs', 'rd')},
         'T3_poscenter_3_early': {f: T.pos_center(B[f], P, maxpos=2) for f in FEAT},
         'T4_rz_avg_reconstruction': {'rz': avg}}
    if Pdev is not None:   # T1 with the position table frozen on the DEV pool (no use of the scored pool's own statistics)
        Bd = T.base(Pdev); C['T1b_poscenter_3_devtable'] = {f: T.pos_center_table(B[f], P, T.pos_table(Bd[f], Pdev)) for f in FEAT}
    return C


def raw_for(P, name, cols):
    raw = SD.readout(P)
    if name == 'T5_poscenter_13ch':
        for j in range(13): raw[:, j] = T.pos_center(raw[:, j], P)
        return raw
    for c, x in cols.items(): raw[:, COL[c]] = x
    return raw


def main():
    out = {}
    for bench in ('processbench', 'prmbench'):
        Pdev, e = D[bench, 'C', 'dev']
        for side in ('dev', 'test'):
            P, e = D[bench, 'C', side]; bt = S.Boot(P.group); fw = first_wrong(P); m_ = strata(P, fw, e)
            C = candidates(P, Pdev if side == 'test' else None); C['T5_poscenter_13ch'] = {}
            res, cell = {}, {}
            for nm, cols in C.items():
                raw = raw_for(P, nm, cols); X = L.r0_cols(raw, P.act, P.off)
                ev, s, f, _ = S.step_eval(P, raw); res[nm] = RA.score_flags(P, f, bt.W, bt.gi)
                feats = {}
                for ft in FEAT:
                    j = COL[ft]
                    feats[ft] = dict(a_raw=float(sauc(raw[:, j], *m_)), a_R0=float(sauc(X[:, j], *m_)), b=within_auc(raw[:, j], P.off, fw))
                r = dict(feat=feats, fused_wauc=within_auc(s, P.off, fw), W_cs_rz_rd=[ev['W'][j] for j in (CS, RZ, RD)], lsml_K=ev['lsml']['K'])
                if bench == 'processbench':
                    pred = L.pb_predict(f, P.off); er = P.lab >= 0
                    r['pb_pred'] = dict(early=100 * float(np.mean(pred[er] < P.lab[er])), exact=100 * float(np.mean(pred[er] == P.lab[er])),
                                        late=100 * float(np.mean(pred[er] > P.lab[er])), at_step0=100 * float(np.mean(pred[er] == 0)))
                    r['F1'] = res[nm]['F1']
                cell[nm] = r
            for nm in C:
                for mm in (['PRMScore'] if bench == 'prmbench' else ['SLA']):
                    d = res[nm]['_boot'][mm] - res['base']['_boot'][mm]
                    cell[nm].update(metric=mm, point=float(res[nm]['_boot'][mm][0]), delta=float(d[0]),
                                    ci=[float(np.quantile(d[1:], .025)), float(np.quantile(d[1:], .975))])
            out[f'{bench}/{side}'] = cell
            for nm, r in cell.items():
                print(bench, side, f'{nm:26s}', r['metric'], round(r['point'], 2), round(r['delta'], 2), [round(x, 2) for x in r['ci']],
                      'fw', round(r['fused_wauc'], 4), {k: [round(v[q], 3) for q in ('a_raw', 'a_R0', 'b')] for k, v in r['feat'].items()}, flush=True)
    json.dump(out, open(HERE / 'FINAL_EVAL.json', 'w'), indent=1)


if __name__ == '__main__':
    main()

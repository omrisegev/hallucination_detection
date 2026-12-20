"""Seam mask experiment: evaluate BASE vs FIX with the frozen method of record (TELE16 top10 readout, R0, L-SML, GAP).
Stages run in the pre-registered order: reproduction check (BASE) -> dev -> test. CPU.

    python evaluate.py repro | dev | test
"""
import json, os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAP = ROOT / 'results/ssl_feature_diagnostics_v1_2026-11-26/replay/snapshot'
os.environ['HD_ROOT'] = str(SNAP)
sys.path.insert(0, str(SNAP / 'results/ssl_one_experiment_v1'))
import ssl_lib as L  # noqa: E402
import ssl_data as D  # noqa: E402

assert Path(L.FU.__file__).resolve() == SNAP / 'spectral_utils/fusion_utils.py'
W_BASE = Path(r'C:\Users\omris\TAU\hd_collection_data\ssl_one_experiment_v1')
W_FIX = HERE / 'W_fix'            # steps/STEPS_<bench>_C.npz = hard links of steps/STEPS_<bench>_FIX.npz; inputs from W_BASE
GOLD = ROOT / 'results/prm_boost_processbench_v1/local/processbench_gold.json'
DRAWS, SEED = 2000, 0


def pools(W):
    split = json.load(open(W_BASE / 'inputs/SPLIT.json'))
    gold = {g['uid']: g for g in json.load(open(GOLD))}
    labels = json.load(open(W_BASE / 'inputs/prmbench_C_labels.json'))
    return {b: D.load_pool(W, b, 'C', split, gold, labels) for b in ('processbench', 'prmbench')}


def method_of_record(P):
    raw = D.readout(P); X = L.r0_cols(raw, P.act, P.off); s, Wt, meta = L.lsml_linear(X); f = L.gap_flags(s, P.off)
    return s, f, meta


def per_answer(P, s, f):
    """Per-answer quantities from which every metric (and its bootstrap) is a weighted mean / count sum."""
    if P.bench == 'processbench':
        am = np.array([int(np.argmax(s[a:b])) for a, b in zip(P.off[:-1], P.off[1:])])
        pred = L.pb_predict(f, P.off)
        return dict(argmax=am, pred=pred)
    return dict(C=L.counts_by_answer(P.err, f, P.keep, P.off))


def metrics_w(P, q, w):
    """Metrics with answer weights w (bootstrap draw counts of the answer's group; ones = point estimate)."""
    if P.bench == 'prmbench':
        return dict(PRMScore=float(L.official_from_counts((w[:, None] * q['C']).sum(0))))
    err = P.lab != -1; lab = P.lab
    hit = (q['argmax'] == lab); sla_hit = (q['pred'] == lab)
    we = w * err
    out = dict(hit1=100 * float((we * hit).sum() / we.sum()),
               early_alarm=100 * float((we * ((q['pred'] >= 0) & (q['pred'] < lab))).sum() / we.sum()),
               argmax_step0=100 * float((we * (q['argmax'] == 0)).sum() / we.sum()),
               argmax_step0_all=100 * float((w * (q['argmax'] == 0)).sum() / w.sum()))
    hm, sm = [], []
    for sub in L.SUBSETS:
        m = we * (P.sub == sub)
        hm.append(100 * (m * hit).sum() / m.sum()); sm.append(100 * (m * sla_hit).sum() / m.sum())
    out['hit1_macro'] = float(np.mean(hm)); out['SLA'] = float(np.mean(sm))
    return out


def draws(P):
    u, gi = np.unique(P.group, return_inverse=True)
    rng = np.random.default_rng(SEED); G = len(u)
    Wg = np.vstack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(DRAWS)]).astype(float)
    return Wg[:, gi]          # (DRAWS, answers)


def compare(Pb, Pf, side):
    assert (Pb.uids == Pf.uids).all() and (Pb.off == Pf.off).all()
    sb, fb, mb = method_of_record(Pb); sf, ff, mf = method_of_record(Pf)
    qb, qf = per_answer(Pb, sb, fb), per_answer(Pf, sf, ff)
    one = np.ones(Pb.n); B = metrics_w(Pb, qb, one); F = metrics_w(Pf, qf, one)
    Wd = draws(Pb)
    bb = [metrics_w(Pb, qb, w) for w in Wd]; bf = [metrics_w(Pf, qf, w) for w in Wd]
    out = {}
    for k in B:
        d = np.array([y[k] - x[k] for x, y in zip(bb, bf)])
        out[k] = dict(BASE=round(B[k], 3), FIX=round(F[k], 3), delta=round(F[k] - B[k], 3),
                      ci95=[round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)])
    extra = dict(side=side, answers=int(Pb.n), groups=int(len(np.unique(Pb.group))),
                 lsml_K=dict(BASE=mb['K'], FIX=mf['K']))
    if Pb.bench == 'processbench':
        extra['wrong_answers'] = int((Pb.lab != -1).sum())
        extra['pb_metrics_check_SLA'] = dict(BASE=L.pb_metrics(qb['pred'], Pb.lab, Pb.sub)['macro SLA'],
                                             FIX=L.pb_metrics(qf['pred'], Pf.lab, Pf.sub)['macro SLA'])
    else:
        extra['prmscore_check'] = dict(BASE=L.prmscore(Pb.err, fb, Pb.keep, Pb.off), FIX=L.prmscore(Pf.err, ff, Pf.keep, Pf.off))
    return dict(metrics=out, info=extra)


def main(stage):
    PB = pools(W_BASE)
    res_p = HERE / 'RESULTS.json'
    R = json.load(open(res_p)) if res_p.exists() else {}
    if stage == 'repro':
        rep = {}
        for b, P in PB.items():
            s, f, _ = method_of_record(P)
            full = L.pb_metrics(L.pb_predict(f, P.off), P.lab, P.sub)['macro SLA'] if b == 'processbench' else L.prmscore(P.err, f, P.keep, P.off)
            Pt = P.subset(P.side == 'test'); st, ft, _ = method_of_record(Pt)
            test = L.pb_metrics(L.pb_predict(ft, Pt.off), Pt.lab, Pt.sub)['macro SLA'] if b == 'processbench' else L.prmscore(Pt.err, ft, Pt.keep, Pt.off)
            rep[b] = dict(metric='SLA' if b == 'processbench' else 'PRMScore', full_pool=round(full, 2), test=round(test, 2))
        want = dict(processbench=dict(full_pool=38.62), prmbench=dict(full_pool=68.26, test=68.05))
        ok = all(abs(rep[b][k] - v) <= .01 for b in want for k, v in want[b].items())
        R['reproduction'] = dict(BASE=rep, stored=want, status='PASS' if ok else 'FAIL')
        print(json.dumps(R['reproduction'], indent=1))
    else:
        assert R.get('reproduction', {}).get('status') == 'PASS', 'reproduction must pass first'
        if stage == 'test':
            assert 'dev' in R, 'dev first'
        PF = pools(W_FIX)
        R[stage] = {b: compare(PB[b].subset(PB[b].side == stage), PF[b].subset(PF[b].side == stage), stage) for b in PB}
        print(json.dumps(R[stage], indent=1))
        if stage == 'test':
            h = R['test']['processbench']['metrics']['hit1']; p = R['test']['prmbench']['metrics']['PRMScore']
            go = h['ci95'][0] > 0 and p['delta'] >= -.3
            R['verdict'] = dict(rule='GO if PB test hit@1 delta CI lower bound > 0 AND PRMBench test PRMScore delta >= -0.3',
                                pb_hit1_delta=h['delta'], pb_hit1_ci=h['ci95'], prmb_prmscore_delta=p['delta'],
                                verdict='GO' if go else 'NO-GO')
            print(json.dumps(R['verdict'], indent=1))
    json.dump(R, open(res_p, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])

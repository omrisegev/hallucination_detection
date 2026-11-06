"""Q4 reviewer scratch: cross-stage combinations on the rigorous-recipe carries (read-only on the repo).

Each arm is ONE change against C10 (or C13 where named); labels are used only to score and in label_* fields.
  ISOK      count k_a = round(sum_a q_iso), q_iso = increasing isotonic regression of P on the carry ranking r
            (stage 4's calibration map, fitted label-free on the scored steps), ranking unchanged.
            Stage 4 used q_iso only with a GLOBAL threshold (b2); its effect under the per-answer rule (a) was never
            isolated. Run on C10 (vs C10) and on C13 (vs C13).
  TIEGV     C10's group vote, except at majority ties (even groups; AND in pairs) the vote is C13's GAP on the group's
            own continuous score. Changes only tie steps (13-32% of steps in even groups).
  GVPAIR    C13's vote only in 2-member groups (the "GV for pairs" variant never run); groups >= 3 keep majority.
  GVBIG     C13's vote only in groups of >= 3; pairs keep AND. GVPAIR and GVBIG decompose C13 by group size.
  C5b1h     within-group SML (Step 498 C5: member log-odds weights + MAP vote, groups >= 3) on C10's orientation,
            scored under (a) and under stage 4's hybrid plug-in threshold b1h, plus the labelled oracle b1h ceiling.
Parity: C10/C13 via markov_stage3/run.py:carry (asserted against group_gap_vote.method and both RESULTS.json);
our own method() with rule 'maj'/'gv' reproduces carry bit for bit; our b1h reproduces stage4 RESULTS.json for C10/C13.
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression

RR = Path('/Users/osegev/Desktop/hallucination_detection/.worktrees/rigorous-recipe/results/rigorous_recipe_v1')
OUT = Path(__file__).resolve().parent


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


S3 = _load('rr_markov_stage3_run', RR / 'markov_stage3/run.py')
CAL = _load('rr_count_calibration', RR.parent / 'count_calibration_v1/calib.py')
G, W, E, S8, M, C, SC, R10 = S3.G, S3.W, S3.E, S3.S8, S3.M, S3.C, S3.SC, S3.G.R10
REF10, REF13 = S3.REF10, S3.REF13
REF4 = json.loads((RR / 'stage4_decision/RESULTS.json').read_text())
NGRID = 1000


def method(c, X, ab, rule, within='EQ'):
    """C10 (rule='maj') / C13 (rule='gv') with the group-vote rule and the within-group rule as the only switches."""
    s, g, _ = C.lsml(X, X[:, 0])
    V = C.votes(SimpleNamespace(c=c), X, s, ab)
    Xo = np.column_stack([(X[:, j] if (j == 0 or np.corrcoef(X[:, j], s)[0, 1] >= 0) else -X[:, j]) for j in range(X.shape[1])])
    Xo = (Xo - Xo.mean(0)) / Xo.std(0)
    groups = np.unique(g[g >= 0]); ag = None; VG, XG, info = [], [], []
    for k in groups:
        idx = np.flatnonzero(g == k)
        if len(idx) >= 3:
            la = int(np.flatnonzero(idx == 0)[0]) if 0 in idx else None
            fl, _ = R10.group_flips(Xo[:, idx], la, s)
            for col in idx[fl]:
                Xo[:, col] = -Xo[:, col]
                V[:, col] = -V[:, col] if col in ab else np.where(S8.gap_flags(c, Xo[:, col]), 1., -1.)
        if 0 in idx: ag = len(VG)
        Vk, Xk = V[:, idx], Xo[:, idx]
        if within == 'SML' and len(idx) >= 3:
            sp = M.spectral_binary(Vk, anchor=0); w = W.lw(sp['psi'], sp['eta'])
            pk = float(np.clip(sp['prevalence'], .01, .99))
            maj = np.where(SC.posterior(Vk, sp['psi'], sp['eta'], pk) > .5, 1., -1.)
            xs = Xk @ w
        else:
            maj = np.where(Vk.mean(1) > 0, 1., -1.); xs = Xk.mean(1)
        xs = (xs - xs.mean()) / xs.std()
        gv = np.where(S8.gap_flags(c, xs), 1., -1.)
        tie = Vk.mean(1) == 0
        if rule == 'maj':
            v = maj
        elif rule == 'gv':
            v = gv
        elif rule == 'tiegv':
            v = np.where(tie, gv, maj)
        elif rule == 'gvpair':
            v = gv if len(idx) == 2 else maj
        elif rule == 'gvbig':
            v = gv if len(idx) >= 3 else maj
        else:
            raise ValueError(rule)
        info.append(dict(size=int(len(idx)), rate=float((v > 0).mean()), rate_maj=float((maj > 0).mean()), tie=float(tie.mean())))
        VG.append(v); XG.append(xs)
    VG, XG = np.column_stack(VG), np.column_stack(XG)
    sp = M.spectral_binary(VG, anchor=ag); pi = float(np.clip(sp['prevalence'], .01, .99))
    P = SC.posterior(VG, sp['psi'], sp['eta'], pi)
    w = W.lw(sp['psi'], sp['eta']); rank = XG @ w
    k = np.rint(np.add.reduceat(P, c.off[:-1])).astype(int)
    return dict(rank=rank, P=P, k=k, F0=E.topk_flags(rank, c.off, k), prev=float(sp['prevalence']), w=w, ag=ag,
                collapse=bool(sp['prevalence'] > .5 or (ag is not None and w[ag] < 0)), groups=info, VG=VG)


def within_order(score, off):
    n = np.diff(off); aid = np.repeat(np.arange(len(n)), n)
    o = np.lexsort((-score, aid)); pos = np.empty(len(score), int); pos[o] = np.arange(len(score)) - off[aid[o]]
    return pos


def run(bench, prm, rep):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off; n = np.diff(off)
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    mstep = keep & np.repeat(ans_eval, n)
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    key = f'{bench}|{prm}|{rep}'

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    def true_score(F):
        return float(E.official_from_counts((E.counts_by_answer(c, F) * ans_eval[:, None]).sum(0), c.bench)) * (1. if bench == 'prmbench' else 100.)

    def summ(s, F, extra=None):
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        o = dict(**S8.point(c, s), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                 zero_flag_answers=float((kf[ka] == 0).mean()), label_mae_k=float(np.abs(kf[ka] - tk[ka]).mean()),
                 label_rho_k=float(spearmanr(kf[ka], tk[ka]).statistic))
        o.update(extra or {}); return o

    def b1h(r, oracle=False):
        rank, P = r['rank'], r['P']; pos = within_order(rank, off)
        grid = np.r_[np.unique(np.quantile(P[mstep], np.linspace(0, 1, NGRID))), np.inf]
        rule = lambda t: pos < np.repeat(np.add.reduceat((P > t).astype(int), off[:-1]), n)
        if oracle:
            vals = np.array([true_score(rule(t)) for t in grid])
        else:
            vals = np.array([CAL.plug_in(P[mstep], rule(t)[mstep]) for t in grid])
        return rule(grid[int(np.argmax(vals))])

    res = {}; stt = {}
    base = {}
    for cname, arm in (('C10', 'C10'), ('C13', 'GV')):
        r = S3.carry(c, X, ab, arm)               # asserts inside S3 are not run here; assert explicitly below
        ref = G.method(c, X, ab, arm)
        assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['F0'], ref['F0']) and np.array_equal(r['P'], ref['P'])
        mine = method(c, X, ab, 'maj' if cname == 'C10' else 'gv')
        assert np.array_equal(mine['rank'], r['rank']) and np.array_equal(mine['P'], r['P']) and np.array_equal(mine['F0'], r['F0']), f'own-method parity {cname} {key}'
        s0 = st(r['rank'], r['F0']); stt[cname] = s0
        o = summ(s0, r['F0'], dict(prev=r['sp']['prevalence']))
        refj = REF10[key]['C10_0'] if cname == 'C10' else REF13[key]['GV']
        assert abs(o['gap_prmscore'] - refj['gap_prmscore']) < 1e-9, f'json parity {cname} {key}'
        Fb = b1h(mine)
        sb = st(r['rank'], Fb); ob = S8.point(c, sb)
        assert abs(ob['gap_prmscore'] - REF4[key][cname]['b1h']['gap_prmscore']) < 1e-9, f'stage4 b1h parity {cname} {key}'
        res[cname] = o; base[cname] = mine
        # ISOK on this carry
        iso = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(r['rank'][mstep], r['P'][mstep])
        q = iso.predict(r['rank']); kq = np.rint(np.add.reduceat(q, off[:-1])).astype(int)
        Fq = E.topk_flags(r['rank'], off, kq); sq = st(r['rank'], Fq); nm = f'{cname}.ISOK'; stt[nm] = sq
        res[nm] = summ(sq, Fq, dict(minus_carry=S8.boot(c, sq, s0, Wa), sum_q=float(q.sum()), sum_P=float(r['P'].sum()),
                                     n_changed_answers=int((kq != r['k'])[ka].sum())))
    s10 = stt['C10']
    for rule in ('tiegv', 'gvpair', 'gvbig'):
        r = method(c, X, ab, rule); s = st(r['rank'], r['F0']); nm = f'C10.{rule.upper()}'; stt[nm] = s
        res[nm] = summ(s, r['F0'], dict(prev=r['prev'], collapse=r['collapse'], groups=r['groups'],
                                         minus_carry=S8.boot(c, s, s10, Wa), minus_C13=S8.boot(c, s, stt['C13'], Wa),
                                         n_changed_votes=int((r['VG'] != base['C10']['VG']).sum()) if r['VG'].shape == base['C10']['VG'].shape else None))
    # C5 within-group on C10 orientation: (a), b1h, labelled oracle b1h
    r5 = method(c, X, ab, 'maj', within='SML'); s5 = st(r5['rank'], r5['F0']); stt['C10.C5'] = s5
    res['C10.C5'] = summ(s5, r5['F0'], dict(prev=r5['prev'], collapse=r5['collapse'], minus_carry=S8.boot(c, s5, s10, Wa)))
    F5 = b1h(r5); s5b = st(r5['rank'], F5)
    sb10 = st(base['C10']['rank'], b1h(base['C10']))
    res['C10.C5.b1h'] = summ(s5b, F5, dict(minus_carry=S8.boot(c, s5b, s10, Wa), minus_C10b1h=S8.boot(c, s5b, sb10, Wa),
                                           minus_C5a=S8.boot(c, s5b, s5, Wa)))
    F5o = b1h(r5, oracle=True); s5o = st(r5['rank'], F5o)
    res['label_oracle_C10.C5.b1h'] = summ(s5o, F5o, dict(minus_carry=S8.boot(c, s5o, s10, Wa)))
    res['_true_prev'] = float(err[mstep].mean())
    return res


def main():
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    if len(sys.argv) > 1:
        cells = [tuple(sys.argv[1:4])]
    out = {}
    for b, p, rep in cells:
        t0 = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep)
        print(f'{b} {p} {rep} {time.time() - t0:.0f}s parity OK  true prev {r["_true_prev"]:.3f}', flush=True)
        for nm, x in r.items():
            if nm.startswith('_'):
                continue
            line = (f"   {nm:24s} {x['gap_prmscore']:6.2f} wAUC {x['within_auc']:.3f} fl/err {x['flags_over_errors']:.2f}"
                    f" rho_k {x['label_rho_k']:.3f} mae {x['label_mae_k']:.2f}")
            if 'prev' in x:
                line += f" prev {x['prev']:.3f}"
            for k in ('minus_carry', 'minus_C13', 'minus_C10b1h', 'minus_C5a'):
                if k in x:
                    d = x[k]['official']; line += f" | {k[6:]} {d['delta']:+.2f}[{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]"
            if x.get('collapse'):
                line += ' COLLAPSE'
            print(line, flush=True)
    if len(sys.argv) == 1:
        (OUT / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t = time.time(); main(); print(f'{time.time() - t:.0f}s')

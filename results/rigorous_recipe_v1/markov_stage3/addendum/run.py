"""Stage 3 addendum (Omri 2026-11-06, after a three-agent audit of stage 3): the arms the plan required but stage 3
did not run, the estimator variants it computed but did not use, and simple asymmetric flag rules. Same carries C10 /
C13, same cells, same paired bootstrap. ONE change per arm against the named base. Labels: scoring and label_* only.

A. HMM variants (base: the carry; readouts COUNT = k from sum q with the carry ranking, RANK = ranking by q with
   the carry's k, as in stage 3):
   od.plain    lambda = off-diagonal-only lag-1 projection (stage 3 computed and logged it, never used it)
   od.corr     the same with the within-answer permutation correction
   corr.tlit   stage 3's primary chain (corrected lambda) with the plan's literal softening tau = 1/K_eff = DEFF/K
               (stage 3 ran tau = K_eff/K = 1/DEFF, which is 1 by construction)
   corr.pi1    stage 3's primary chain with pi_1 clipped to [.01, .99], the carry's own prevalence convention
               (stage 3 clipped pi_1 to [0, 1], so the first-step posterior was 0 in 5/8 C10 cells)
B. Flag rules (base: the carry; the ranking is unchanged, so within-AUC is unchanged by construction):
   FILL        Step 491's naive fill, auto18_spectral_v1/run.py:fill verbatim, p = the carry's posterior
               (the comparison the plan requires; stage 3 omitted it)
   FILL.lam    FILL with log rho from stage 3's corrected chain (a, b) instead of the posterior's transitions
   HOLE        unflagged step with flags at t-1 and t+1 -> flag
   FWD         unflagged step with a flag at t-1 -> flag (forward run extension)
   BWD         unflagged step with a flag at t+1 -> flag (the time-reversed control of FWD)
   <rule>.K    count fixed: the rule's new flags replace the same number of the answer's lowest-ranked carry flags
   <rule>.KM   count-matched control: the rule's per-answer count, flags = the top of the carry ranking.
               <rule> minus <rule>.KM isolates WHERE the rule puts the extra flags from HOW MANY it adds.
C. Validity test calibration: the corrected statistic C_2 - lambda C_1 under a TRUE chain with GAP votes (SIM.json,
   STAT|GAP, 8 reps) gives the test's own bias band; each cell is classified against it.
Parity: carries via markov_stage3/run.py:carry with its asserts; stage 3's primary arm is re-derived and asserted
against markov_stage3/RESULTS.json; FILL is asserted equal to A18.fill.
python run.py -> RESULTS.json, run.log (stdout)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S3DIR = HERE.parent


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


S3 = _load('rr_markov_stage3_run', S3DIR / 'run.py')
MK, C, G, H = S3.MK, S3.C, S3.G, S3.H
W, E, S8, M = S3.W, S3.E, S3.S8, S3.M
A18 = C.A18
REF3 = json.loads((S3DIR / 'RESULTS.json').read_text())
SIM = json.loads((S3DIR / 'SIM.json').read_text())
CARRIES = S3.CARRIES


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def fill_ab(p, F, off, keep, a, b):
    """A18.fill with (a, b) given instead of estimated from the posterior's transitions."""
    first = np.zeros(len(p), bool); first[off[:-1]] = True
    last = np.zeros(len(p), bool); last[off[1:] - 1] = True
    lr = logit(np.array(a)) - logit(np.array(b))
    nb = (np.r_[False, F[:-1]] & ~first).astype(float) + (np.r_[F[1:], False] & ~last).astype(float)
    add = ~F & (nb > 0) & keep & (1 / (1 + np.exp(-(logit(p) + lr * nb))) > .5)
    return F | add, dict(a=float(a), b=float(b), log_rho=float(lr), added=int(add.sum()))


def count_fixed(Fadd, F0, rank, off, keep):
    """The rule's new flags replace the same number of the answer's lowest-ranked carry flags (kept steps)."""
    F = F0.copy(); skipped = 0
    for a, b in zip(off[:-1], off[1:]):
        new = np.flatnonzero(Fadd[a:b] & ~F0[a:b] & keep[a:b])
        if not len(new):
            continue
        old = np.flatnonzero(F0[a:b] & keep[a:b])
        if len(old) < len(new):
            skipped += 1; continue
        drop = old[np.argsort(rank[a:b][old], kind='stable')[:len(new)]]
        F[a + new] = True; F[a + drop] = False
    return F, skipped


def null_band():
    """Mean and sd of the corrected validity statistic under a true stationary chain with GAP votes."""
    out = {}
    for reg in ('PRMBench-like', 'Socratic-like'):
        v = np.array([r_['valid_corr'] for r_ in SIM[f'{reg}|STAT|GAP']['rows']])
        out[reg] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), n=int(len(v)))
    return out


def run(bench, prm, rep, band):
    c, ans_eval, X, ab, wk = W.load(bench, prm, rep); off = c.off; n = np.diff(off)
    keep, err = c.keep.astype(bool), c.err.astype(bool)
    first = np.zeros(off[-1], bool); first[off[:-1]] = True
    last = np.zeros(off[-1], bool); last[off[1:] - 1] = True
    tk = np.add.reduceat((err & keep).astype(int), off[:-1]); ka = keep[off[:-1]] & ans_eval
    mstep = keep & np.repeat(ans_eval, n); ansid = np.repeat(np.arange(len(n)), n)
    Wb, inv, _ = E.boot_weights(c); Wa = Wb[:, inv]
    key = f'{bench}|{prm}|{rep}'

    def st(score, F):
        wa = E.per_answer_auc(c.err, score, off, wk); wa[~ans_eval] = np.nan
        return wa, E.counts_by_answer(c, F) * ans_eval[:, None]

    def summarize(s, F, F0):
        kf = np.add.reduceat((F & keep).astype(int), off[:-1])
        add = F & ~F0 & mstep; rem = F0 & ~F & mstep
        return dict(**S8.point(c, s), flags_over_errors=float(kf[ka].sum() / tk[ka].sum()),
                    zero_flag_answers=float((kf[ka] == 0).mean()), n_added=int(add.sum()), n_removed=int(rem.sum()),
                    n_answers_changed=int(len(np.unique(ansid[add | rem]))),
                    label_prec_added=float(err[add].mean()) if add.any() else None,
                    label_prec_removed=float(err[rem].mean()) if rem.any() else None)

    res = dict(_label=dict(step_err_rate=float(err[mstep].mean())))
    reg = 'PRMBench-like' if bench == 'prmbench' else 'Socratic-like'
    for cname, arm in CARRIES.items():
        r = S3.carry(c, X, ab, arm); ref = G.method(c, X, ab, arm)
        assert np.array_equal(r['rank'], ref['rank']) and np.array_equal(r['F0'], ref['F0']) and np.array_equal(r['P'], ref['P']), f'parity {cname} {key}'
        rank, F0, P, VG, sp, pi = r['rank'], r['F0'], r['P'], r['VG'], r['sp'], r['pi']
        stc = st(rank, F0); o = {cname: summarize(stc, F0, F0)}
        o[cname]['precision'] = float(err[F0 & mstep].mean())
        assert abs(o[cname]['gap_prmscore'] - REF3[key][cname][cname]['gap_prmscore']) < 1e-9, f'stage3 parity {cname} {key}'
        d3 = REF3[key][cname]['_diag']
        xv = VG - VG.mean(0); u = sp['u']
        prof = S3.lag_profile(xv, off, u, n, Wa)
        assert abs(prof['lam_corr'] - d3['votes']['lam_corr']) < 1e-12 and abs(prof['lam_plain_offdiag'] - d3['votes']['lam_plain_offdiag']) < 1e-12
        lam_od_plain = prof['lam_plain_offdiag']
        lam_od_corr, od_clip = MK.corrected_lambda(prof['offdiag']['rho'][1] - prof['offdiag']['perm'][1], n)
        pi1 = MK.first_step_prevalence(VG, off, sp['delta'], sp['eta'])
        C0 = xv.T @ xv / len(xv); deff = MK.design_effect(C0, u, r['w']); K = VG.shape[1]
        le1, le0 = H.log_emissions(VG, sp['psi'], sp['eta'])
        diag = dict(lam_plain=prof['lam_plain'], lam_corr=prof['lam_corr'], lam_od_plain=lam_od_plain,
                    lam_od_corr=lam_od_corr, lam_od_corr_clipped=bool(od_clip), pi1=pi1, deff=deff, K=int(K),
                    tau_literal=float(deff / K))
        vc = prof['valid_corr']; b_ = band[reg]
        z = (vc['d'] - b_['mean']) / b_['sd']
        diag['validity'] = dict(d=vc['d'], ci=vc['ci'], ci_excludes_0=bool(vc['ci'][0] > 0 or vc['ci'][1] < 0),
                                null_mean=b_['mean'], null_sd=b_['sd'], z_vs_null=float(z),
                                robust_reject=bool((vc['ci'][0] > 0 or vc['ci'][1] < 0) and abs(z) > 2))
        stt = {cname: stc}

        def hmm_arm(tag, lam, tau, p1):
            a_, b_, pinf, cl = MK.chain_from_moments(lam, pi, p1, n)
            q, _, _, _ = H.forward_backward(tau * le1, tau * le0, off, p1, a_, b_)
            kq = np.rint(np.add.reduceat(q, off[:-1])).astype(int)
            rq = q + 1e-9 * (rank - rank.min()) / np.ptp(rank)
            out = {}
            for rd, (score, F) in (('COUNT', (rank, E.topk_flags(rank, off, kq))), ('RANK', (rq, E.topk_flags(rq, off, r['k'])))):
                nm = f'{cname}.{tag}.{rd}'; s = st(score, F)
                o[nm] = summarize(s, F, F0); o[nm]['minus_carry'] = S8.boot(c, s, stc, Wa)
                o[nm]['chain'] = dict(lam=lam, a=a_, b=b_, pi_inf=pinf, pi1=p1, tau=tau, clipped=cl)
                out[rd] = o[nm]
            return out
        prim = hmm_arm('corr', prof['lam_corr'], 1., pi1)             # parity with stage 3's primary arm
        for rd in ('COUNT', 'RANK'):
            assert abs(prim[rd]['gap_prmscore'] - REF3[key][cname][f'{cname}.corr.t1.{rd}']['gap_prmscore']) < 1e-9, f'primary parity {cname} {rd} {key}'
            o.pop(f'{cname}.corr.{rd}')
        hmm_arm('od.plain', lam_od_plain, 1., pi1)
        hmm_arm('od.corr', lam_od_corr, 1., pi1)
        hmm_arm('corr.tlit', prof['lam_corr'], deff / K, pi1)
        hmm_arm('corr.pi1', prof['lam_corr'], 1., float(np.clip(pi1, .01, .99)))

        a3, b3, _, _ = MK.chain_from_moments(prof['lam_corr'], pi, pi1, n)
        Ffill, finfo = A18.fill(P, F0, off, keep)
        Fchk, _ = fill_ab(P, F0, off, keep, finfo['a'], finfo['b'])
        assert np.array_equal(Ffill, Fchk), f'fill parity {cname} {key}'
        rules = dict(FILL=Ffill, HOLE=F0 | (~F0 & keep & np.r_[False, F0[:-1]] & ~first & np.r_[F0[1:], False] & ~last),
                     FWD=F0 | (~F0 & keep & np.r_[False, F0[:-1]] & ~first),
                     BWD=F0 | (~F0 & keep & np.r_[F0[1:], False] & ~last))
        rules['FILL.lam'], finfo_lam = fill_ab(P, F0, off, keep, a3, b3)
        diag['fill'] = finfo; diag['fill_lam'] = finfo_lam
        for nm, F in list(rules.items()):
            if nm in ('HOLE', 'FWD', 'FILL'):
                rules[nm + '.K'], sk = count_fixed(F, F0, rank, off, keep); diag[f'{nm}.K_skipped'] = sk
                kk = np.add.reduceat(F.astype(int), off[:-1])
                rules[nm + '.KM'] = E.topk_flags(rank, off, kk)
        for nm, F in rules.items():
            full = f'{cname}.{nm}'; s = st(rank, F); stt[full] = s
            o[full] = summarize(s, F, F0); o[full]['minus_carry'] = S8.boot(c, s, stc, Wa)
        for nm in ('HOLE', 'FWD', 'FILL'):
            o[f'{cname}.{nm}']['minus_KM'] = S8.boot(c, stt[f'{cname}.{nm}'], stt[f'{cname}.{nm}.KM'], Wa)
        o['_diag'] = diag; res[cname] = o
    return res


def main():
    band = null_band()
    print('validity null band (true chain, GAP votes):', {k: (round(v['mean'], 4), round(v['sd'], 4)) for k, v in band.items()}, flush=True)
    cells = [('prmbench', p, 'R1') for p in M.PRMS] + [('socratic', p, 'R0') for p in M.PRMS]
    out = dict(_null_band=band)
    for b, p, rep in cells:
        t = time.time(); r = out[f'{b}|{p}|{rep}'] = run(b, p, rep, band)
        print(f"{b} {p} {rep} {time.time() - t:.0f}s parity OK  step err rate {r['_label']['step_err_rate']:.3f}", flush=True)
        for cn in CARRIES:
            o = r[cn]; d = o['_diag']; v = d['validity']
            print(f"  {cn}: PRMS {o[cn]['gap_prmscore']:.2f} fl/err {o[cn]['flags_over_errors']:.2f} prec {o[cn]['precision']:.3f}"
                  f" | lam plain {d['lam_plain']:.3f} corr {d['lam_corr']:.3f} od {d['lam_od_plain']:.3f} od.corr {d['lam_od_corr']:.3f}"
                  f" pi1 {d['pi1']:.3f} tau_lit {d['tau_literal']:.3f} | valid {v['d']:+.3f} z {v['z_vs_null']:+.1f} robust {v['robust_reject']}"
                  f" | fill a,b {d['fill']['a']:.3f},{d['fill']['b']:.3f} lam-fill a,b {d['fill_lam']['a']:.3f},{d['fill_lam']['b']:.3f}", flush=True)
            for nm, x in o.items():
                if nm.startswith('_') or nm == cn:
                    continue
                m_ = x['minus_carry']['official']
                line = (f"     {nm:18s} {x['gap_prmscore']:.2f} wAUC {x['within_auc']:.3f} fl/err {x['flags_over_errors']:.2f}"
                        f" d {m_['delta']:+.2f}{np.round(m_['ci'], 2)} add {x['n_added']} rem {x['n_removed']}"
                        + (f" prec+ {x['label_prec_added']:.3f}" if x['label_prec_added'] is not None else ''))
                if 'minus_KM' in x:
                    k_ = x['minus_KM']['official']; line += f"  vsKM {k_['delta']:+.2f}{np.round(k_['ci'], 2)}"
                print(line, flush=True)
    (HERE / 'RESULTS.json').write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    t0 = time.time(); main(); print(f'{time.time() - t0:.0f}s')

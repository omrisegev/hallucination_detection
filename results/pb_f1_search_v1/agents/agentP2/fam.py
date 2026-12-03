"""agentP2 LABEL-FREE threshold families on the frozen agentS2 pseudo-benchmark (fast evaluator + rules).
Every family maps (answers, steps, metadata) -> kept GAP flags; parameters are chosen by the pseudo-metric only.
"""
import numpy as np
import p2lib as P

L = P.L


class Pseudo:
    """Fast, exact re-implementation of agentS2 pseudo_metric (checked against PS.pseudo_metric in check())."""

    def __init__(self, Q, bench):
        self.Q, self.bench = Q, bench
        self.off = Q['off']; self.na = len(self.off) - 1; self.np = Q['npair']
        self.ans = np.repeat(np.arange(self.na), np.diff(self.off))
        self.kerr = Q['kerr']; self.sub = Q['sub']; self.isw = self.kerr >= 0
        if bench == 'prmbench':
            self.err = np.zeros(self.off[-1], bool); w = self.isw
            self.err[self.off[:-1][w] + self.kerr[w]] = True
        self.subsets = L.SUBSETS
        self.cstep = np.repeat(~self.isw, np.diff(self.off))

    def predict(self, flags):
        idx = np.flatnonzero(flags); a = self.ans[idx]
        pred = np.full(self.na, -1)
        if len(idx):
            fi = np.r_[True, a[1:] != a[:-1]]; pred[a[fi]] = idx[fi] - self.off[a[fi]]
        return pred

    def pb_parts(self, flags, amask=None):
        """Per subset (ea, ca, F1) on the pseudo answers in amask (default all)."""
        pred = self.predict(flags); out = {}
        am = np.ones(self.na, bool) if amask is None else amask
        for s in self.subsets:
            e = am & (self.sub == s) & self.isw; k = am & (self.sub == s) & ~self.isw
            if not e.any() or not k.any(): out[s] = (np.nan, np.nan, np.nan); continue
            ea = 100 * float(np.mean(pred[e] == self.kerr[e])); ca = 100 * float(np.mean(pred[k] == -1))
            out[s] = (ea, ca, 2 * ea * ca / (ea + ca) if ea + ca else 0.)
        return out

    def metric(self, flags, amask=None):
        if self.bench == 'processbench':
            parts = self.pb_parts(flags, amask)
            return float(np.nanmean([parts[s][2] for s in self.subsets]))
        if amask is None:
            return L.prmscore(self.err, flags, np.ones(len(flags), bool), self.off)
        sm = np.repeat(amask, np.diff(self.off))
        C = L.counts_by_answer(self.err, flags, sm, self.off).sum(0)
        return float(L.official_from_counts(C))

    def check(self, flags):
        a = self.metric(flags); b = P.PS.pseudo_metric(self.bench, flags, self.off, self.kerr, self.sub)
        assert abs(a - b) < 1e-9, (a, b)
        return a


# ------------------------------------------------------------------ rules (common signature: (D, params) -> kept flags)
def ref_of(D, cmask_steps=None):
    """sg at GAP-flagged pseudo-clean steps (optionally restricted)."""
    m = D['f'] & D['cstep'] if cmask_steps is None else D['f'] & D['cstep'] & cmask_steps
    return D['sg'][m]


def any_by_answer(x, off):
    return np.add.reduceat(x.astype(int), off[:-1]) > 0


def rule_global(D, tau):
    return D['f'] & (D['sg'] > tau)


def rule_step_tau(D, tau_step):
    return D['f'] & (D['sg'] > tau_step)


def rule_hysteresis(D, tau_hi, tau_lo):
    op = any_by_answer(D['f'] & (D['sg'] > tau_hi), D['off'])
    return D['f'] & (D['sg'] > tau_lo) & np.repeat(op, np.diff(D['off']))

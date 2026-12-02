"""Stage 1: parity. Reproduce SynCal's dev head-2 weights, partition, flags and dev metric through this folder's path."""
import time

import numpy as np

import ps_common as P

EXPECTED_PART = {'processbench': P.canon([[1, 4, 5], [6, 7, 8, 10], [2, 11, 12], [9], [13, 14, 15], [0, 3]])}
EXPECTED_METRIC = {'processbench': 43.636, 'prmbench': 68.91}


def main():
    out = {}
    for bench in ('processbench', 'prmbench'):
        t0 = time.time()
        dv = P.load_dev(bench)
        z = dv.z
        rg = P.L.RankGauss(dv.raw, dv.act)
        x2 = rg(dv.raw, dv.act)
        x2_err = float(np.abs(x2 - z['head2_input']).max())
        assert x2_err < 1e-12, x2_err
        s1 = P.head1_score(dv.raw, dv.act, dv.off)
        t1 = time.time()
        fit = P.head2_fit(x2, s1)
        t_fit = time.time() - t1
        w_err = float(np.abs(fit.w2 - z['weights2']).max())
        s_err = float(np.abs(fit.s2 - z['score2']).max())
        assert w_err < 1e-10 and s_err < 1e-9, (w_err, s_err)
        # the red-team / experiment path (G.fit_maps) gives the same weights
        maps = P.G.fit_maps(dv.raw, dv.act, dv.off, 'lsml')
        g_err = float(np.abs(maps.w2 - fit.w2).max())
        assert g_err < 1e-12, g_err
        tau = P.G.TAU[bench]
        flags = dv.gap & (fit.s2 > tau)
        assert np.array_equal(flags, z['flags_final'].astype(bool)) and np.array_equal(flags, dv.syn)
        m_frozen = P.metric(bench, flags, dv.lab)
        k = P.G.syncal_count(bench, dv.syn, dv.off)
        tau_k, flags_k, info = P.G.transfer(bench, dv.gap, fit.s2, k, dv.off)
        m_count = P.metric(bench, flags_k, dv.lab)
        rec = dict(n_answers=int(len(dv.off) - 1), n_steps=int(dv.off[-1]), n_groups=int(len(np.unique(dv.group))),
                   x2_maxabs_vs_head2_input=x2_err, w2_maxabs_vs_frozen=w_err, s2_maxabs_vs_frozen=s_err,
                   w2_maxabs_vs_G_fit_maps=g_err, K=fit.K, partition=P.pstr(fit.part),
                   w2=[round(float(v), 4) for v in fit.w2], cross_weights=fit.cross, within_weights=fit.within,
                   groups_in_fit_order=fit.groups, residual=fit.residual, grouping_diag=fit.diag,
                   frozen_tau=tau, metric_frozen_tau=m_frozen, k=k, tau_count=tau_k, metric_count=m_count,
                   count_info=info, flags_count_equal_frozen=bool(np.array_equal(flags_k, flags)),
                   seconds_head2_fit=t_fit, seconds_total=time.time() - t0)
        if bench == 'processbench':
            rec['pb_parts_frozen'] = P.pb_parts(flags, dv.lab)
            rec['pb_parts_count'] = P.pb_parts(flags_k, dv.lab)
            assert fit.part == EXPECTED_PART[bench], fit.part
        assert abs(m_frozen - EXPECTED_METRIC[bench]) < 5e-4, m_frozen
        assert abs(m_count - EXPECTED_METRIC[bench]) < 5e-4, m_count
        out[bench] = rec
        print(bench, 'PARITY PASS', dict(K=fit.K, part=rec['partition'], metric_frozen=round(m_frozen, 4),
                                         metric_count=round(m_count, 4), k=k, w2=rec['w2'], fit_s=round(t_fit, 3)),
              flush=True)
    P.save(P.OUT / 'parity.json', out)


if __name__ == '__main__':
    main()

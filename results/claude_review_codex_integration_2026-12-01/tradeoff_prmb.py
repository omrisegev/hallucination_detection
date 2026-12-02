import importlib.util, numpy as np
V = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
spec = importlib.util.spec_from_file_location('r', '/Users/osegev/Desktop/hallucination_detection/results/ssl_position_recalibration_dev_v1_2026-12-01/run.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
L = R.L
z = np.load(f'{V}/prmbench_arm_scores.npz', allow_pickle=False)
d = np.load('/Users/osegev/Desktop/hallucination_detection/results/ssl_feature_diagnostics_v1_2026-11-26/replay/prmbench_dev.npz', allow_pickle=False)
assert np.array_equal(z['uids'], d['uids']) and np.array_equal(z['off'], d['off'])
off, err, keep = d['off'], d['err'].astype(bool), d['keep'].astype(bool)
n = len(off) - 1
evalmask = z['fold'] == 'evaluation'
flat_eval = np.repeat(evalmask, np.diff(off))
off_eval = np.r_[0, np.cumsum(np.diff(off)[evalmask])]
arms = ['syncal', 'original_recalibrated', 'step_position', 'step_and_token_position']
for panel in ('full_dev', 'evaluation'):
    print(f'=== PRMBench {panel}')
    print(f'{"arm":26s} {"calibrated":>24s} | {"oracle-max":>10s} {"flag%":>6s} | PRMScore @flag-rate 9%   10%   11.4%  12%   13%')
    for arm in arms:
        s2, gap = z[f'{arm}_s2'], z[f'{arm}_gap']
        tcal = float(z['syncal_tau']) if arm == 'syncal' else float(z[f'{arm}_tau_full' if panel == 'full_dev' else f'{arm}_tau_eval'])
        if panel == 'full_dev': sel, o = slice(None), off
        else: sel, o = flat_eval, off_eval
        def ps(t):
            f = (gap & (s2 > t))[sel]
            return L.prmscore(err[sel], f, keep[sel], o), 100 * f[keep[sel]].mean()
        cal = ps(tcal)
        cand = np.quantile(s2[gap], np.linspace(0, 1, 301))
        c = np.array([ps(t) for t in cand])
        k = c[:, 0].argmax()
        at = [c[np.abs(c[:, 1] - q).argmin(), 0] for q in (9, 10, 11.4, 12, 13)]
        print(f'{arm:26s} PS={cal[0]:5.2f} flag%={cal[1]:5.2f} | {c[k,0]:10.2f} {c[k,1]:6.2f} | ' + '  '.join(f'{x:5.2f}' for x in at))

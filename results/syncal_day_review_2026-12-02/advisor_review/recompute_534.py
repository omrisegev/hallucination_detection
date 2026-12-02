"""Q5: recompute the four arms on four cells from FROZEN_<bench>_<side>.npz with own labels/metrics/bootstrap."""
import json
import sys
import numpy as np

sys.path.insert(0, '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/'
                   '9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review')
import common as C  # noqa: E402

ARMS = ('syncal_frozen', 'corrected_global', 'corrected_global_change_point', 'syncal_change_point')
CONTRASTS = (('corrected_global_change_point', 'syncal_frozen'), ('corrected_global', 'syncal_frozen'),
             ('corrected_global_change_point', 'corrected_global'), ('syncal_change_point', 'syncal_frozen'),
             ('corrected_global_change_point', 'syncal_change_point'))
REPLAY = C.ROOT + '/results/ssl_feature_diagnostics_v1_2026-11-26/replay/{}_dev.npz'

out = {}
for bench in ('processbench', 'prmbench'):
    for side in ('dev', 'test'):
        lab = C.labels(bench, side)
        fz = np.load(C.FROZEN534.format(bench, side), allow_pickle=False)
        assert np.array_equal(fz['uids'], lab['uids']), (bench, side, 'uids')
        assert np.array_equal(fz['off'], lab['off']), (bench, side, 'off')
        checks = ['uids/off equal frozen']
        if side == 'dev':                         # cross-check own labels against the archived dev label arrays
            rp = np.load(REPLAY.format(bench), allow_pickle=False)
            assert np.array_equal(rp['uids'], lab['uids'])
            assert np.array_equal(rp['group'], lab['group'])
            if bench == 'processbench':
                assert np.array_equal(rp['lab'], lab['lab'])
                assert np.array_equal(rp['sub'], lab['sub'])
            else:
                assert np.array_equal(rp['err'], lab['err'])
                assert np.array_equal(rp['keep'], lab['keep'])
            checks.append('own labels == replay dev arrays')
        W, gi, G = C.boot_weights(lab['group'])
        cell = dict(n_answers=int(len(lab['uids'])), n_steps=int(lab['off'][-1]), n_groups=int(G), checks=checks, arms={},
                    contrasts={})
        rows = {}
        for arm in ARMS:
            flags = fz[arm].astype(bool)
            if bench == 'processbench':
                pred = C.first_flag(flags, lab['off'])
                f1, parts = C.pb_f1_boot(pred, lab['lab'], lab['sub'], gi, W)
                rows[arm] = f1
                err = lab['lab'] >= 0
                cell['arms'][arm] = dict(F1=float(f1[0]), ci=[float(np.percentile(f1[1:], 2.5)), float(np.percentile(f1[1:], 97.5))],
                                         exact=int((err & (pred == lab['lab'])).sum()), clean=int((~err & (pred < 0)).sum()),
                                         opened=int((pred >= 0).sum()), step0_first=int((pred == 0).sum()),
                                         step0_hits=int(((pred == 0) & (lab['lab'] == 0)).sum()),
                                         per_subset={s: dict(err_acc=float(parts[s][0][0]), clean_acc=float(parts[s][1][0]),
                                                             F1=float(parts[s][2][0])) for s in C.SUBSETS})
            else:
                sc = C.prmscore_boot(flags, lab['err'], lab['keep'], lab['off'], gi, W)
                rows[arm] = sc
                cell['arms'][arm] = dict(PRMScore=float(sc[0]), ci=[float(np.percentile(sc[1:], 2.5)), float(np.percentile(sc[1:], 97.5))],
                                         flagged_steps=int(flags.sum()), flagged_steps_in_mask=int((flags & lab['keep']).sum()))
        for a, b in CONTRASTS:
            cell['contrasts'][f'{a} - {b}'] = C.summarize(rows[a] - rows[b])
        if bench == 'processbench':                 # per-subset share of the cgcp - syncal gain
            for a in ('corrected_global', 'corrected_global_change_point'):
                d = {s: cell['arms'][a]['per_subset'][s]['F1'] - cell['arms']['syncal_frozen']['per_subset'][s]['F1']
                     for s in C.SUBSETS}
                tot = sum(d.values())
                cell[f'per_subset_delta_{a}'] = {s: dict(delta=v, share_of_sum=v / tot if tot else None) for s, v in d.items()}
        out[f'{bench}_{side}'] = cell
        print(bench, side, 'n', cell['n_answers'], 'groups', G)
        for arm in ARMS:
            m = cell['arms'][arm]
            key = 'F1' if bench == 'processbench' else 'PRMScore'
            extra = f" exact={m['exact']} clean={m['clean']} opened={m['opened']} step0_first={m['step0_first']}" if bench == 'processbench' else ''
            print(f'  {arm:32s} {key}={m[key]:.4f} ci=[{m["ci"][0]:.2f},{m["ci"][1]:.2f}]{extra}')
        for k, v in cell['contrasts'].items():
            print(f'  {k:65s} {v["delta"]:+.4f} [{v["ci"][0]:+.2f},{v["ci"][1]:+.2f}] share<=0={v["share_le0"]:.4f}')
        if bench == 'processbench':
            for a in ('corrected_global', 'corrected_global_change_point'):
                print('  per-subset delta', a, {s: round(v['delta'], 2) for s, v in cell[f'per_subset_delta_{a}'].items()})

json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/stdout', 'w'), indent=1)

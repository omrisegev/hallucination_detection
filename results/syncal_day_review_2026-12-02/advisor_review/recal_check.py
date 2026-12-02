"""Q4/Q5: the corrected score at its own label-free (synthetic) recalibration versus at SynCal's borrowed count (dev only)."""
import sys
import numpy as np
SCR = '/private/tmp/claude-501/-Users-osegev-Desktop-hallucination-detection/9394be66-d0da-4fe2-bf98-ab6490268aeb/scratchpad/advisor_review'
sys.path.insert(0, SCR)
import common as C  # noqa: E402
for bench in ('processbench', 'prmbench'):
    lab = C.labels(bench, 'dev')
    fz = np.load(C.FROZEN534.format(bench, 'dev'), allow_pickle=False)
    W, gi, G = C.boot_weights(lab['group'])
    v = {}
    for a in ('syncal_frozen', 'corrected_global', 'corrected_global_recalibrated'):
        fl = fz[a].astype(bool)
        if bench == 'processbench':
            p = C.first_flag(fl, lab['off'])
            v[a] = C.pb_f1_boot(p, lab['lab'], lab['sub'], gi, W)[0]
            extra = f'opened={int((p >= 0).sum())}'
        else:
            v[a] = C.prmscore_boot(fl, lab['err'], lab['keep'], lab['off'], gi, W)
            extra = f'flagged_steps={int(fl.sum())}'
        print(bench, a, round(float(v[a][0]), 3), extra)
    s = C.summarize(v['corrected_global_recalibrated'] - v['syncal_frozen'])
    print(bench, 'recalibrated - syncal_frozen', f"{s['delta']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] share<=0 {s['share_le0']:.4f}")

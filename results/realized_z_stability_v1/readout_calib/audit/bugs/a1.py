import json, sys, numpy as np
R='/home/user/hallucination_detection/results'
sys.path.insert(0, R+'/ssl_one_experiment_v1'); sys.path.insert(0, R+'/realized_z_stability_v1/readout_calib')
import ssl_data as SD, ssl_lib as L
from calib import W, GOLD, first_wrong, strata, sauc
SEL=json.load(open(R+'/realized_z_stability_v1/readout_calib/SELECTION.json'))
print('SEL key order == TOK11:', list(SEL['per_channel_choice'])==L.TOK11)
split=json.load(open(W/'inputs/SPLIT.json')); gold={g['uid']:g for g in json.load(open(GOLD))}; labels=json.load(open(W/'inputs/prmbench_C_labels.json'))
for bench in ('processbench','prmbench'):
    C=SD.load_pool(W,bench,'C',split,gold,labels)
    raw=SD.readout(C)
    d=[np.nanmax(np.abs(SD.candidate(C,c,'top10')-raw[:,c])) for c in range(11)]
    print(bench,'max|cand top10 - readout|',max(d), 'nan in readout', np.isnan(raw[:,:11]).sum())
    ne=C.nonempty
    print(' empty steps', (~ne).sum(), 'NaN in hard on nonempty', np.isnan(C.hard[ne]).sum(), 'NaN top[:,:,0] nonempty', np.isnan(C.top[ne][:,:,0]).sum())
    # top sorted desc?
    t=C.top[ne].astype(float); dd=np.diff(t,axis=2); print(' top sorted desc violations', np.nansum(dd>1e-6))
    # top10 recomputed from top vs hard[:,:,0]
    print(' top10 from top vs stored', np.nanmax(np.abs(np.nanmean(t[:,:,:10],2)-C.hard[ne][:,:,0])))
    # p90 >= median, mean plausibility; median<=top1
    h=C.hard[ne]; print(' p90>=median frac', np.mean(h[:,:,3]>=h[:,:,2]-1e-6), ' top10>=mean frac', np.mean(h[:,:,0]>=h[:,:,1]-1e-6))
    print(' ntok<10 share', np.mean(C.ntok[ne]<10), 'ntok<20', np.mean(C.ntok[ne]<20), 'ntok>48', np.mean(C.ntok[ne]>48))
    # empty-step candidate behaviour PRMB
    if bench=='prmbench':
        for r in ('top1','top10','mean','p90'):
            v=SD.candidate(C,0,r); print('  empty steps cand',r,'nan',np.isnan(v).sum())

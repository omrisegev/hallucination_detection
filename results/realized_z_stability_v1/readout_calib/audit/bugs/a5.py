import json, sys, numpy as np
R='/home/user/hallucination_detection/results'
sys.path.insert(0, R+'/ssl_one_experiment_v1'); sys.path.insert(0, R+'/realized_z_stability_v1/readout_calib')
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA
from calib import W, GOLD
from fusion import raw_with
split=json.load(open(W/'inputs/SPLIT.json')); gold={g['uid']:g for g in json.load(open(GOLD))}; labels=json.load(open(W/'inputs/prmbench_C_labels.json'))
for bench in ('processbench','prmbench'):
    C=SD.load_pool(W,bench,'C',split,gold,labels); P=C.subset(C.side=='test')
    for rule in ('top10','per_channel'):
        ev,s,f,X=S.step_eval(P,raw_with(P,rule)); nfl=np.add.reduceat(f.astype(int),P.off[:-1])
        if bench=='processbench':
            pred=L.pb_predict(f,P.off); e=P.lab>=0
            print(bench,rule,'mean flags/answer %.2f'%nfl.mean(),'err answers: early %.3f exact %.3f late %.3f'%(np.mean(pred[e]<P.lab[e]),np.mean(pred[e]==P.lab[e]),np.mean(pred[e]>P.lab[e])))
        else:
            r=RA.score_flags(P,f); print(bench,rule,'mean flags/answer %.2f'%nfl.mean(),{k:round(v,3) for k,v in r.items() if not k.startswith('_')})

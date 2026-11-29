import json, sys, numpy as np
R='/home/user/hallucination_detection/results'
sys.path.insert(0, R+'/ssl_one_experiment_v1'); sys.path.insert(0, R+'/realized_z_stability_v1/readout_calib')
import ssl_data as SD, ssl_lib as L, ssl_stages as S
from calib import W, GOLD
A=json.load(open('a2.json'))
for b,rows in A.items():
    t=np.array([r[2] for r in rows]); p=np.array([r[3] for r in rows]); wt=np.array([r[7] for r in rows]); wp=np.array([r[8] for r in rows])
    sgn=np.array(json.load(open(R+'/realized_z_stability_v1/readout_calib/SELECTION.json'))['sign'])
    print(b,'oriented(syn sign) mean t10->pick %.4f->%.4f'%(np.mean((t-.5)*sgn+.5),np.mean((p-.5)*sgn+.5)),
      '| sign-free mean %.4f->%.4f'%(np.mean(abs(t-.5)+.5),np.mean(abs(p-.5)+.5)),
      '| within sign-free %.4f->%.4f'%(np.mean(abs(wt-.5)+.5),np.mean(abs(wp-.5)+.5)))
    print('  channels where sign-free raw SA drops:', [(r[0],round(abs(r[2]-.5),3),round(abs(r[3]-.5),3)) for r in rows if abs(r[3]-.5)<abs(r[2]-.5)-1e-9])
    print('  channels where real raw-top10 direction disagrees with synthetic sign:', [r[0] for r,s in zip(rows,sgn) if np.sign(r[2]-.5)!=s])
# cumulative swaps
SEL=json.load(open(R+'/realized_z_stability_v1/readout_calib/SELECTION.json')); per=list(SEL['per_channel_choice'].values())
split=json.load(open(W/'inputs/SPLIT.json')); gold={g['uid']:g for g in json.load(open(GOLD))}; labels=json.load(open(W/'inputs/prmbench_C_labels.json'))
for bench in ('prmbench','processbench'):
    C=SD.load_pool(W,bench,'C',split,gold,labels); P=C.subset(C.side=='test'); raw=SD.readout(P); seq=[]
    for c in range(11):
        if per[c]=='top10': continue
        raw[:,c]=SD.candidate(P,c,per[c]); ev,s,f,X=S.step_eval(P,raw); seq.append((L.TOK11[c],round(ev['main'],2),ev['lsml']['K']))
    print(bench,'cumulative swaps (channel order):',seq)

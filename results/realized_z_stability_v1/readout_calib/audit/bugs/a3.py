import json, sys, numpy as np
R='/home/user/hallucination_detection/results'
sys.path.insert(0, R+'/ssl_one_experiment_v1'); sys.path.insert(0, R+'/realized_z_stability_v1/readout_calib')
import ssl_data as SD, ssl_lib as L, ssl_stages as S, run_analysis as RA
from calib import W, GOLD, first_wrong, strata, sauc
from fusion import raw_with
from a2 import within
SEL=json.load(open(R+'/realized_z_stability_v1/readout_calib/SELECTION.json'))
per=list(SEL['per_channel_choice'].values())
split=json.load(open(W/'inputs/SPLIT.json')); gold={g['uid']:g for g in json.load(open(GOLD))}; labels=json.load(open(W/'inputs/prmbench_C_labels.json'))
def main_metric(P,f):
    r=RA.score_flags(P,f); return r['PRMScore'] if P.bench=='prmbench' else r['SLA']
for bench in ('prmbench','processbench'):
    C=SD.load_pool(W,bench,'C',split,gold,labels); edges=np.quantile(np.log(np.maximum(C.ntok,1)),[1/3,2/3])
    P=C.subset(C.side=='test'); fw=first_wrong(P); m=strata(P,fw,edges)
    base=SD.readout(P)
    arms={'top10':raw_with(P,'top10'),'per_channel':raw_with(P,'per_channel'),'global':raw_with(P,'global')}
    pc_exact=raw_with(P,'per_channel').copy()
    for c in range(11):
        if per[c]=='top10': pc_exact[:,c]=base[:,c]
    arms['per_channel_exact_top10']=pc_exact
    print('==',bench,'test')
    for k,raw in arms.items():
        ev,s,f,X=S.step_eval(P,raw)
        print(f' {k:24s} main={ev["main"]:.2f} K={ev["lsml"]["K"]} fusedRawSA={sauc(s,*m):.4f} fusedWithin={within(s,P,fw)[0]:.4f} fused pooled auc_wrong_vs_clean={L.auroc(np.r_[np.ones(P.wrong_step.sum()),np.zeros(P.clean_step.sum())].astype(bool), np.r_[s[P.wrong_step],s[P.clean_step]]):.4f}')
        print('   W:', ' '.join(f'{w:+.2f}' for w in ev['W']))
        print('   groups:', ev['lsml']['groups'])
    # one-at-a-time swap
    print(' one-channel swaps from top10 (to per-channel choice):')
    for c in range(11):
        if per[c]=='top10': continue
        raw=base.copy(); raw[:,c]=SD.candidate(P,c,per[c]); ev,s,f,X=S.step_eval(P,raw)
        print(f'   {L.TOK11[c]:18s}->{per[c]:6s} main={ev["main"]:.2f} fusedWithin={within(s,P,fw)[0]:.4f} W_c={ev["W"][c]:+.3f}')

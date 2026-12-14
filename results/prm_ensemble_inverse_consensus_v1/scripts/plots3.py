import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='/home/user/work/'; T='#191919'; T2='#666666'; GR='#b8b8b8'; BL='#257de0'; OR='#f47230'; AQ='#00b894'
plt.rcParams.update({'font.size':10,'axes.edgecolor':GR,'xtick.color':T2,'ytick.color':T2,'axes.spines.top':False,'axes.spines.right':False})
d=json.load(open(W+'out_check3/RESULTS.json'))
arms=['Qwen-PRM-72B','PURE','RLHFlow','L-SML(3 PRMs)','L-SML(3 PRMs + 48 tele)']
col=[BL,BL,BL,AQ,OR]
f,ax=plt.subplots(1,3,figsize=(14,3.8),sharey=True)
for a,(vals,title,fmt,xm) in zip(ax,[([d['pb'][k]['pb_f1'] for k in arms],'ProcessBench F1','{:.1f}',100),
                                     ([d['pb'][k]['answer_auc'] for k in arms],'ProcessBench answer AUC','{:.3f}',1),
                                     ([d['prmbench'][k]['prmscore'] for k in arms],'PRMBench PRMScore','{:.1f}',100)]):
    y=np.arange(len(arms))[::-1]; a.barh(y,vals,color=col,height=.6)
    for yy,v in zip(y,vals): a.text(v+xm*.01,yy,fmt.format(v),va='center',color=T,fontsize=9)
    a.set_yticks(y,arms); a.set_xlim(0,xm*1.12); a.set_title(title,color=T,fontsize=11,loc='left'); a.grid(axis='x',color='#eeeeee'); a.set_axisbelow(True)
f.suptitle('Check 3: adding 3x16 backbone telemetry channels to the 3-PRM L-SML (orange). PRM weight falls to 5-6%',color=T,x=.01,ha='left')
f.tight_layout(); f.savefig(W+'fig/05_prm3_plus_tele48.png',dpi=150)

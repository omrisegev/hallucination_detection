import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='/home/user/work/'; T='#191919'; T2='#666666'; GR='#b8b8b8'; BL='#257de0'; OR='#f47230'
plt.rcParams.update({'font.size':10,'axes.edgecolor':GR,'axes.labelcolor':T,'xtick.color':T2,'ytick.color':T2,'axes.spines.top':False,'axes.spines.right':False})
r=json.load(open(W+'out_check1/RESULTS.json')); rows=r['rows']
arms=['Qwen-PRM-72B','Qwen-PRM-7B','L-SML(4)','Mean-z(4)','PURE','RLHFlow']
def bars(ax,vals,title,fmt='{:.1f}',xmax=None):
    y=np.arange(len(arms))[::-1]; c=[OR if a=='L-SML(4)' else (GR if a=='Mean-z(4)' else BL) for a in arms]
    ax.barh(y,vals,color=c,height=.6)
    for yy,v in zip(y,vals): ax.text(v+ (xmax or max(vals))*.01,yy,fmt.format(v),va='center',color=T,fontsize=9)
    ax.set_yticks(y,arms); ax.set_title(title,color=T,fontsize=11,loc='left'); ax.set_xlim(0,(xmax or max(vals))*1.12); ax.grid(axis='x',color='#eeeeee'); ax.set_axisbelow(True)
f,ax=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
bars(ax[0],[rows[a]['pb_f1'] for a in arms],'ProcessBench F1 (avg 4 subsets)',xmax=100)
bars(ax[1],[rows[a]['sla_mtg'] for a in arms],'SLA, Mind the Gap protocol (%)',xmax=100)
bars(ax[2],[rows[a]['fe_auc'] for a in arms],'First-error AUC (pooled)','{:.3f}',xmax=1)
f.suptitle('Check 1, ProcessBench: L-SML over 4 PRMs (orange) vs each PRM (blue) and equal-weight mean (gray)',color=T,x=.01,ha='left')
f.tight_layout(); f.savefig(W+'fig/01_pb_lsml_vs_prms.png',dpi=150)
# fig2 within-class corr
d=r['diag']['within_class_corr']; lab=['7B','72B','PURE','RLH']
f,ax=plt.subplots(1,2,figsize=(9,4))
for a,(k,M) in zip(ax,d.items()):
    M=np.array(M); im=a.imshow(M,cmap='Blues',vmin=0,vmax=1)
    for i in range(4):
        for j in range(4): a.text(j,i,f'{M[i,j]:.2f}',ha='center',va='center',color='white' if M[i,j]>.6 else T,fontsize=9)
    a.set_xticks(range(4),lab); a.set_yticks(range(4),lab); a.set_title(f'PB {k}: correlation inside the class',color=T,fontsize=10,loc='left')
f.suptitle('Check 1: conditional independence is violated (7B and 72B correlate .73 inside clean steps)',color=T,x=.01,ha='left')
f.tight_layout(); f.savefig(W+'fig/02_pb_within_class_corr.png',dpi=150)
# fig3 PRMBench
p=json.load(open(W+'out_check1/RESULTS_PRMBENCH.json'))['rows']
f,ax=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
bars(ax[0],[p[a]['prmscore_native_or_quota'] for a in arms],'PRMBench PRMScore (native rule / quota)',xmax=100)
bars(ax[1],[p[a]['step_auc'] for a in arms],'PRMBench step AUC','{:.3f}',xmax=1)
f.suptitle('Check 1b, PRMBench: L-SML(4) ranks steps best, PRMScore ties PRM-72B',color=T,x=.01,ha='left')
f.tight_layout(); f.savefig(W+'fig/03_prmbench_lsml_vs_prms.png',dpi=150)
# fig4 check2
c=json.load(open(W+'out_check2/RESULTS.json')); tr=c['terciles_min_r']
f,ax=plt.subplots(figsize=(7,3.8))
lbl=[f"low min-reward\n{t['range'][0]:.2f}-{t['range'][1]:.2f}\n(n={t['n']})" for t in tr]
lbl=['lowest third\nmin reward .00-.77\n(n=68)','middle third\n.77-.97\n(n=63)','highest third\n.97-1.00\n(n=73)']
v=[100*t['rate_flawed'] for t in tr]
ax.bar(range(3),v,color=[OR,BL,BL],width=.55)
for i,x in enumerate(v): ax.text(i,x+1.5,f'{x:.0f}%',ha='center',color=T)
ax.set_xticks(range(3),lbl); ax.set_ylabel('% with a judge-flagged wrong step'); ax.set_ylim(0,70); ax.grid(axis='y',color='#eeeeee'); ax.set_axisbelow(True)
ax.set_title('Check 2: verifier-correct answers (n=204), by PRM-7B min step reward',color=T,fontsize=11,loc='left')
f.tight_layout(); f.savefig(W+'fig/04_correct_answers_low_score_flawed.png',dpi=150)

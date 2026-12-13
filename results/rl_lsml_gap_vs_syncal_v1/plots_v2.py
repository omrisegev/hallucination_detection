import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
O='/home/user/work/out2/'; R=json.load(open(O+'RESULTS.json')); E=np.load(O+'EVAL_ARRAYS.npz')
C={'LSML_GAP':'#257de0','LSML_THR':'#f2a600','SynCal':'#f47230','PRM':'#00b894'}
L={'LSML_GAP':'TELE16 L-SML R0 + GAP','LSML_THR':'TELE16 L-SML R0 + global threshold (no GAP)','SynCal':'SynCal-simple','PRM':'PRM@0.8 (reference)'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
# fig 1
mets=[('auc_within_answer',None,'Within-answer\nstep AUC'),('f1','native','Step F1\nnative rule'),
      ('f1','cv','Step F1\nCV global threshold'),('first_error_exact','native','First-error exact\nnative rule'),
      ('first_error_exact','cv','First-error exact\nCV threshold')]
fig,ax=plt.subplots(figsize=(11,4.8)); w=.2; x=np.arange(len(mets))
for i,a in enumerate(C):
    v=[R['arms'][a][m] if s is None else R['arms'][a][s][m] for m,s,_ in mets]
    b=ax.bar(x+(i-1.5)*w,v,w-.03,color=C[a],label=L[a])
    for xi,vi in zip(x+(i-1.5)*w,v): ax.text(xi,vi+.01,f'{vi:.2f}',ha='center',fontsize=8,color='#191919')
ax.set_xticks(x,[t for *_,t in mets]); ax.set_ylim(0,1.15); ax.grid(axis='y',color='#e6e6e6'); ax.set_axisbelow(True)
ax.set_title('VPPO Stage A, verifier-wrong answers (1,379 answers, 276 questions, 8,952 steps), main judge reference',fontsize=11)
ax.legend(frameon=False,loc='upper right',ncol=2,bbox_to_anchor=(1,1.0)); fig.tight_layout(); fig.savefig(O+'fig1_metrics.png',dpi=150)
# fig 2 PR curves
y=E['y']; gap=E['gap']
fig,ax=plt.subplots(figsize=(7.5,6))
for a in C:
    s=E['s_'+a]; ts=np.unique(np.quantile(s,np.linspace(0,1,400)))
    P=[];Rc=[]
    for t in ts:
        f=(gap&(s>t)) if a=='LSML_GAP' else (s>t)
        tp=(f&y).sum(); P.append(tp/max(f.sum(),1)); Rc.append(tp/y.sum())
    ax.plot(Rc,P,color=C[a],lw=2,label=L[a])
    for k,mk in (('native','o'),('cv','s')):
        r=R['arms'][a][k]; ax.plot(r['recall'],r['precision'],mk,ms=9,color=C[a],mec='white',mew=2)
ax.plot([],[],'o',color='#666',label='native rule'); ax.plot([],[],'s',color='#666',label='CV global threshold')
ax.axvline(R['arms']['LSML_GAP']['native']['recall'],color='#9c9c9c',ls=':',lw=1)
ax.text(R['arms']['LSML_GAP']['native']['recall']+.01,.32,'GAP count caps recall\n(1.9 flags/answer vs\n2.7 judged error steps)',fontsize=9,color='#666')
ax.axhline(y.mean(),color='#cccccc',lw=1); ax.text(.75,y.mean()-.03,f'base rate {y.mean():.2f}',fontsize=9,color='#666')
ax.set_xlabel('Recall (judged wrong steps)'); ax.set_ylabel('Precision'); ax.set_xlim(0,1); ax.set_ylim(.3,1)
ax.grid(color='#eeeeee'); ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(0.0,0.2),fontsize=9)
ax.set_title('Precision-recall over one global threshold\n(LSML+GAP: threshold applied inside GAP flags)',fontsize=11)
fig.tight_layout(); fig.savefig(O+'fig2_precision_recall.png',dpi=150)

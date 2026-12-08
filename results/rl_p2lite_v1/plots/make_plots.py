import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=json.load(open('PLOT_DATA.json'))
C={'grpo':'#444444','mask':'#c0392b','random':'#2471a3'}
def arm(R): return R.split('_')[1]
def ls(R): return '-' if R.endswith('s1') else '--'
def series(R,src,key):
    d=D[R][src]; xs=sorted(int(s) for s in d if key in d[s]); return xs,[d[str(s)][key] for s in xs]
def panel(ax,src,key,title,ylab,scale=1):
    for R in D:
        if src=='records' and not D[R]['records']: continue
        xs,ys=series(R,src,key); ax.plot(xs,[y*scale for y in ys],ls(R),color=C[arm(R)],lw=1.6,label=R.replace('main_',''))
    ax.axvspan(40.5,60,color='#eeeeee',zorder=0); ax.set_xlim(0,max(max(int(s) for s in D[R][src]) for R in D if D[R][src])+1)
    ax.set_title(title,fontsize=11); ax.set_xlabel('training step'); ax.set_ylabel(ylab); ax.grid(alpha=.3)
fig,axs=plt.subplots(2,3,figsize=(15,8.5))
panel(axs[0,0],'metrics','critic/score/mean','Training reward (share of correct answers)','mean reward')
panel(axs[0,1],'metrics','response_length/mean','Answer length','tokens')
panel(axs[0,2],'metrics','actor/entropy','Policy entropy','nats/token')
panel(axs[1,0],'records','noflag','Wrong answers with NO flag\n(fallback: whole answer penalized)','share of wrong answers',100)
panel(axs[1,1],'records','masked','Wrong answers penalized only\non flagged steps','share of wrong answers',100)
panel(axs[1,2],'metrics','p2/penalized_token_frac','Wrong-answer tokens that get the penalty','share of tokens')
axs[0,0].legend(fontsize=9)
fig.text(.5,.005,'Grey (steps 41+): run before a spot preemption, then discarded; training resumes from the step-40 checkpoint.\nSteps 1-20 of the logged metrics were lost (log overwritten on restart); bottom-left and bottom-middle come from per-step records and cover all steps. Solid = seed 1, dashed = seed 2.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.05,1,1)); fig.savefig('training_curves.png',dpi=130)
# eval bars
ev={'base':(47.56,76.9),'grpo s1':(72.76,87.5),'mask s1':(73.26,87.7),'mask s2':(73.70,87.7),'random s1':(73.15,87.2),'random s2':(72.40,88.3)}
fig,ax=plt.subplots(figsize=(8,4.2)); names=list(ev); cols=['#999999',C['grpo'],C['mask'],C['mask'],C['random'],C['random']]
b=ax.bar(names,[ev[n][0] for n in names],color=cols)
for r,n in zip(b,names): ax.text(r.get_x()+r.get_width()/2,r.get_height()+.6,f'{ev[n][0]:.1f}',ha='center',fontsize=9)
ax.set_ylim(40,80); ax.set_ylabel('avg@8 accuracy (%)'); ax.set_title('Held-out accuracy, 1000 unseen questions, 8 samples each: base vs step 40'); ax.grid(axis='y',alpha=.3)
fig.tight_layout(); fig.savefig('holdout_step40.png',dpi=130)
# recal bars
fig,ax=plt.subplots(figsize=(8,4.2)); import numpy as np
lab=['base (Stage A)','mask s1 step40','random s1 step40']; fr=[19.7,25.4,19.5]; rc=[None,6.1,6.8]
x=np.arange(3); ax.bar(x-.18,fr,.36,label='frozen detector (used in training)',color='#7f8c8d'); ax.bar(x[1:]+.18,rc[1:],.36,label='recalibrated detector',color='#27ae60')
for i,v in enumerate(fr): ax.text(i-.18,v+.5,f'{v}',ha='center',fontsize=9)
for i,v in enumerate(rc):
    if v: ax.text(i+.18,v+.5,f'{v}',ha='center',fontsize=9)
ax.set_xticks(x,lab); ax.set_ylabel('% of wrong answers with no flag'); ax.set_title('Calibration check on the 300 calibration questions'); ax.legend(); ax.grid(axis='y',alpha=.3)
fig.tight_layout(); fig.savefig('recal_step40.png',dpi=130)
print('ok')

"""Export standalone scientific figures for the 14-feature dev ablation."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/auc_weight_matplotlib')
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr,spearmanr

HERE=Path(__file__).resolve().parent
R=json.loads((HERE/'RESULT.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                     'axes.spines.top':False,'axes.spines.right':False})
correlations={}
for bench,title in [('processbench','ProcessBench'),('prmbench','PRMBench')]:
    b=R['benchmarks'][bench]
    old,new=b['methods']['lsml_16'],b['methods']['lsml_14']
    names=new['features']
    indices=[old['features'].index(n)+1 for n in names]
    auc=np.array([b['original_feature_auc'][n] for n in names])
    oldauc=np.array([b['original_feature_auc'][n] for n in old['features']])
    retained=[old['features'].index(n) for n in names]
    upper=max(.425,max(new['weights1']+new['weights2'])+.04)
    correlations[bench]={}
    fig,axes=plt.subplots(1,2,figsize=(14,8.3))
    fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.34,wspace=.18)
    fig.suptitle(f'{title}: 14 features, L-SML refitted',fontsize=21,weight='bold',y=.97)
    fig.text(.5,.91,'Removed energy_innovation (7) and top50_js (9) | Original development split',
             ha='center',color='#475569',fontsize=12)
    for h,ax in enumerate(axes,1):
        w=np.array(new[f'weights{h}'])
        r=float(pearsonr(auc,w).statistic)
        rho=float(spearmanr(auc,w).statistic)
        oldr=float(pearsonr(oldauc,old[f'weights{h}']).statistic)
        same14=float(pearsonr(auc,np.array(old[f'weights{h}'])[retained]).statistic)
        correlations[bench][str(h)]=dict(pearson_r=r,spearman_rho=rho,original_16_pearson_r=oldr,
                                       original_weights_retained_14_pearson_r=same14)
        slope,intercept=np.polyfit(auc,w,1)
        xx=np.array([.32,.89])
        ax.plot(xx,slope*xx+intercept,ls='--',color='#94a3b8',lw=1)
        ax.axvline(.5,ls=':',color='#94a3b8',lw=1.3)
        colors=['#dc4e40' if a<.5 else '#2563a0' for a in auc]
        ax.scatter(auc,w,c=colors,s=190,ec='white',lw=1,zorder=3)
        for i,(a,weight) in enumerate(zip(auc,w)):
            close=[j for j,(aa,ww) in enumerate(zip(auc[:i],w[:i])) if abs(a-aa)<.022 and abs(weight-ww)<.018]
            if close:
                dy=17 if len(close)%2 else -18
                ax.annotate(str(indices[i]),(a,weight),xytext=(15,dy),textcoords='offset points',ha='center',va='center',
                            color='#172b40',fontsize=9,weight='bold',
                            bbox=dict(boxstyle='circle,pad=.2',fc='white',ec=colors[i],lw=.8),
                            arrowprops=dict(arrowstyle='-',color=colors[i],lw=.7),zorder=5)
            else:
                ax.text(a,weight,str(indices[i]),ha='center',va='center',color='white',fontsize=8,weight='bold',zorder=4)
        ax.set(xlim=(.32,.89),ylim=(min(0,float(w.min())-.03),upper),
               xlabel='Feature AUC (first error vs preceding steps)',
               title=f'Head {h}: '+('within-answer normalization' if h==1 else 'dataset normalization'))
        ax.set_ylabel('Signed L-SML coefficient' if h==1 else '')
        ax.grid(alpha=.15)
        ax.text(.04,.96,f'Pearson r = {r:.2f} (16-feature r: {oldr:.2f})\nSpearman ρ = {rho:.2f}',
                transform=ax.transAxes,va='top',bbox=dict(fc='white',ec='none',alpha=.9))
    for i,n in enumerate(names):
        col,row=divmod(i,4)
        fig.text(.075+col*.235,.265-row*.037,f'{indices[i]:2d}  {n}',fontsize=10,
                 color='#dc4e40' if auc[i]<.5 else '#172b40')
    fig.text(.075,.075,'Red: AUC below 0.5. Dashed: descriptive trend. Feature IDs match the original 16-feature plots.',
             fontsize=10,color='#475569')
    fig.text(.075,.047,'Same dev AUC definition as before; removing channels changes the weights, not individual feature AUCs.',
             fontsize=10,color='#475569')
    fig.savefig(HERE/f'{bench}_auc_weight_14.png',dpi=190)
    fig.savefig(HERE/f'{bench}_auc_weight_14.svg')
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12,5.4))
labels=['L-SML\n16 features','Mean\n16 features','L-SML\n14 features','Mean\n14 features']
for ax,(bench,title,metric) in zip(axes,[('processbench','ProcessBench','F1'),('prmbench','PRMBench','PRMScore')]):
    methods=R['benchmarks'][bench]['methods']
    keys=['lsml_16','equal_16','lsml_14','equal_14']
    vals=[methods[k][metric] for k in keys]
    ax.bar(np.arange(4),vals,color=['#94a3b8','#cbd5e1','#2563a0','#53a898'],width=.65)
    for i,v in enumerate(vals):ax.text(i,v+.18,f'{v:.2f}',ha='center',weight='bold')
    ax.set_xticks(range(4),labels)
    ax.set(title=f'{title}: {metric}',ylabel=metric,ylim=((0,51) if bench=='processbench' else (0,77)))
    ax.grid(axis='y',alpha=.15)
fig.suptitle('Matched two-head comparison: each method calibrated on the same synthetic pairs',fontsize=13)
fig.text(.5,.015,'Development evidence only | Same normalization, GAP rule, synthetic objective and threshold grid',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.04,1,.94])
fig.savefig(HERE/'performance.png',dpi=190)
plt.close(fig)
(HERE/'CORRELATIONS.json').write_text(json.dumps(correlations,indent=2)+'\n')
print(json.dumps(correlations,indent=2))

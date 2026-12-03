"""Additional cached-dev controls, aggregation and export verification. No fits.

Step-length control: predefined token-count bins <=8/16/32/64/128/256/>256;
compare onset with preceding steps in the SAME bin, then average within answer.
Raw units retained. This changes only the diagnostic comparison population.
"""
from pathlib import Path
from collections import defaultdict
import csv
import json
import sys
import numpy as np
import run as A

HERE=A.HERE


def read_csv(name):
    return list(csv.DictReader((HERE/name).open()))


def main():
    manifest_path=A.REPLAY/'MANIFEST.json';parity_path=A.REPLAY/'PARITY.json'
    manifest=json.loads(manifest_path.read_text());parity=json.loads(parity_path.read_text())
    assert manifest['status']==parity['status']=='PASS'
    assert manifest['parity_sha256']==A.sha(parity_path)
    all_data=[];length_rows=[];length_sources={};length_summary=[]
    for bench in ('processbench','prmbench'):
        d,c=A.load(bench)
        assert c['sha256']==manifest['exports'][f'{bench}_dev.npz']['sha256']
        lengths=A.REPLAY/f'{bench}_dev_lengths.npz'
        # Carson already discarded every test row before making this input.
        with np.load(lengths,allow_pickle=False) as z:
            assert np.array_equal(z['uids'].astype(str),d['uids'].astype(str))
            assert np.array_equal(z['off'],d['off'])
            ntok=z['ntok'].astype(int);nchar=z['nchar'].astype(int)
        assert ntok.shape==(d['s'],) and (ntok>=0).all()
        bins=np.digitize(ntok,[8,16,32,64,128,256],right=True)
        matrices,scores,_,_,_,_=A.per_answer(d)
        allx=np.column_stack((d['raw'],d['score1'],d['score2']))
        x=np.column_stack((matrices['raw']['onset_auc'],scores['score1']['onset_auc'],scores['score2']['onset_auc']))
        matched=np.full_like(x,np.nan);paircounts=np.zeros(d['n'],int)
        onset_ntok=np.full(d['n'],np.nan);pre_ntok=np.full(d['n'],np.nan)
        for i,(a,b) in enumerate(zip(d['off'][:-1],d['off'][1:])):
            f=int(d['lab'][i])
            if not d['eligible'][i] or f<=0:continue
            onset_ntok[i]=ntok[a+f];pre_ntok[i]=ntok[a:a+f].mean()
            pre=np.arange(a,a+f)[bins[a:a+f]==bins[a+f]]
            paircounts[i]=len(pre)
            if not len(pre):continue
            matched[i]=((allx[a+f]>allx[pre])+.5*(allx[a+f]==allx[pre])).mean(0)
        names=list(d['names'])+['score1','score2']
        for domain in sorted(set(d['domain']))+(['ALL'] if bench=='processbench' else []):
            mask=d['eligible']&((d['domain']==domain) if domain!='ALL' else True)
            for j,name in enumerate(names):
                for statistic,v in [('onset_auc',x[:,j]),
                    ('onset_auc_all_preceding_same_answers',np.where(np.isfinite(matched[:,j]),x[:,j],np.nan)),
                    ('onset_auc_same_step_token_bin',matched[:,j])]:
                    values=v[mask];n=int(np.isfinite(values).sum())
                    length_rows.append(dict(bench=bench,domain=domain,feature=name,statistic=statistic,n=n,
                        mean=A.means(values),status='ok' if n>=10 else 'insufficient'))
            length_summary.append(dict(bench=bench,domain=domain,onset_ntok=A.summaries(onset_ntok[mask]),
                preceding_mean_ntok=A.summaries(pre_ntok[mask]),
                n_onset_answers_with_matched_predecessor=int((mask&(paircounts>0)).sum()),
                n_matched_pairs=int(paircounts[mask].sum()),
                step_token_counts=A.summaries(ntok[np.repeat(mask,d['lens'])])))
        length_sources[str(lengths)]=dict(bytes=lengths.stat().st_size,sha256=A.sha(lengths))
        all_data.append((d,x,matched,names))
    A.save_csv('step_length_controls.csv',length_rows)
    # Shared cluster draw keys retained across benchmarks if actual group strings match.
    pb,xpb,mpb,names=all_data[0];pr,xpr,mpr,_=all_data[1]
    joint=dict(n=pb['n']+pr['n'],group=np.r_[pb['group'],pr['group']],
        stratum=np.r_[pb['stratum'],pr['stratum']],bench='crossbenchmark_dev')
    bs=A.Bootstrap(joint);cross=[]
    left=np.r_[np.zeros(pb['n'],bool),pr['eligible']]
    for domain in sorted(set(pb['domain']))+['ALL']:
        right=np.r_[pb['eligible']&((pb['domain']==domain) if domain!='ALL' else True),np.zeros(pr['n'],bool)]
        for stat,x in [('onset_auc',np.vstack((xpb,xpr))),('onset_auc_same_step_token_bin',np.vstack((mpb,mpr)))]:
            cross.extend(A.contrast_rows(joint,bs,x,names,'raw_features_or_frozen_score',stat,left,right,
                                        f'PRMBench minus PB {domain}'))
    # Length-matched own-author contrasts and PB domain contrasts, clustered by question.
    own_bs=A.Bootstrap(pb)
    for domain in sorted(set(pb['domain'])):
        if 'omni' not in domain and 'olympiad' not in domain:continue
        own=(pb['domain']==domain)&(pb['generator']==A.OWN)&pb['eligible']
        other=(pb['domain']==domain)&(pb['generator']!=A.OWN)&(pb['generator']!='')&pb['eligible']
        cross.extend(A.contrast_rows(pb,own_bs,mpb,names,'raw_features_or_frozen_score',
                     'onset_auc_same_step_token_bin',own,other,f'{domain}: own_generator minus other_generators'))
    A.save_csv('crossbenchmark_and_length_contrasts.csv',cross)
    # Aggregate exact per-answer contribution vectors; source CSV keeps every vector.
    groups=defaultdict(lambda:dict(n=0,onset=0.,competitor=0.,margin=0.,score_margin=0.,loses=0))
    with (HERE/'competition.csv').open() as file:
        for row in csv.DictReader(file):
            key=(row['bench'],row['domain'],row['head'],row['side'],row['feature'])
            v=groups[key];v['n']+=1
            for out,col in [('onset','onset_contribution'),('competitor','competitor_contribution'),('margin','contribution_margin'),('score_margin','score_margin')]:v[out]+=float(row[col])
            score=float(row['score_margin']);v['loses']+=int(score<=0 if row['side']=='pre' else score<0)
    vectors=[]
    for key,v in groups.items():
        bench,domain,head,side,feature=key;n=v['n']
        vectors.append(dict(bench=bench,domain=domain,head=int(head),side=side,feature=feature,n=n,
            onset_contribution=v['onset']/n,competitor_contribution=v['competitor']/n,
            contribution_margin=v['margin']/n,score_margin=v['score_margin']/n,competitor_wins_rate=v['loses']/n))
    A.save_csv('competition_summary.csv',vectors)
    # Independently check direct onset AUC against Mann-Whitney ranks for every feature.
    independent=[]
    for d,x,matched,names in all_data:
        ncheck=0;errmax=0.
        for i in np.flatnonzero(d['eligible']&(d['lab']>0)):
            a=d['off'][i];f=int(d['lab'][i]);v=d['raw'][a:a+f+1]
            y=np.arange(f+1)==f;got=A.auc_cols(y,v)
            errmax=max(errmax,float(np.max(np.abs(got-x[i,:16]))));ncheck+=16
        assert errmax<1e-12
        independent.append(dict(bench=d['bench'],feature_answer_checks=ncheck,max_abs_difference=errmax))
    plot_controls(all_data,length_rows,vectors)
    summary=dict(scope='Additional DEV-only controls and independently verified feature diagnostic summaries; no scoring recipe changes',
        analysis_sources={p.name:dict(path=str(p),sha256=A.sha(p)) for p in (HERE/'run.py',Path(__file__),HERE/'PLAN.json')},
        original_ref=manifest['commit'],export_manifest=dict(path=str(manifest_path),sha256=A.sha(manifest_path)),
        replay_parity=dict(path=str(parity_path),sha256=A.sha(parity_path)),
        source_lengths=length_sources,independent_onset_auc_check=independent,
        source_group_string_overlap_between_benchmarks=len(set(pb['group'])&set(pr['group'])),
        lengths=length_summary,
        primary_feature_metrics=[row for row in read_csv('feature_metrics.csv') if row['statistic'] in ('onset_auc','full_first_top1','all_error_within_auc','all_error_pooled_auc')],
        step_length_controls=length_rows,crossbenchmark_contrasts=cross,
        competition_summary=vectors,
        reliability_note='At least 10 eligible answers AND 10 question groups per contrast arm. Controlled contrasts with <1800 finite bootstrap draws are marked insufficient_bootstrap_support; no interval or claim. Pointwise intervals are exploratory.',
        outputs={p.name:dict(bytes=p.stat().st_size,sha256=A.sha(p)) for p in sorted(HERE.iterdir()) if p.suffix in ('.png','.csv')})
    A.write_json(HERE/'SUMMARY.json',summary)
    print(json.dumps(dict(status='PASS',primary_checks=independent,length_rows=len(length_rows),cross_contrasts=len(cross),
        summary_path=str(HERE/'SUMMARY.json'),summary_sha256=A.sha(HERE/'SUMMARY.json')),indent=2))


def plot_controls(all_data,length_rows,vectors):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=all_data[0][3]
    rows=[];labels=[]
    for d,_,_,_ in all_data:
        for domain in sorted(set(d['domain'])):
            for stat in ('onset_auc_all_preceding_same_answers','onset_auc_same_step_token_bin'):
                found={r['feature']:r for r in length_rows if r['bench']==d['bench'] and r['domain']==domain and r['statistic']==stat}
                n=found[names[0]]['n']
                rows.append([found[name]['mean'] for name in names]);labels.append(f'{domain} (N={n}): '+('all preceding, same answers' if stat=='onset_auc_all_preceding_same_answers' else 'same token-length bin'))
    x=np.asarray(rows,float)
    fig,ax=plt.subplots(figsize=(16,7))
    im=ax.imshow(np.ma.masked_invalid(x),vmin=.35,vmax=.9,cmap='RdYlGn',aspect='auto')
    ax.set_xticks(range(len(names)),names,rotation=48,ha='right',fontsize=9);ax.set_yticks(range(len(labels)),labels,fontsize=9)
    for i in range(len(labels)):
        for j in range(len(names)):
            if np.isfinite(x[i,j]):ax.text(j,i,f'{x[i,j]:.2f}',ha='center',va='center',fontsize=8)
    ax.set_title('Does the channel gap remain when onset and preceding steps have similar token length?\nDev only; fixed token bins; eligible answer counts in step_length_controls.csv',fontsize=12)
    fig.colorbar(im,ax=ax,label='Within-answer onset AUC',shrink=.8);fig.tight_layout()
    fig.savefig(HERE/'step_length_matched_auc.png',dpi=170);plt.close(fig)
    # Weighted contribution margin compares exactly the same two scored steps.
    feat=names[:16];rows=[];labels=[]
    for bench,domain in sorted({(v['bench'],v['domain']) for v in vectors}):
        for side in ('pre','later'):
            rr={v['feature']:v for v in vectors if v['bench']==bench and v['domain']==domain and v['head']==2 and v['side']==side}
            rows.append([rr.get(name,{}).get('contribution_margin',np.nan) for name in feat]);labels.append(f'{domain}: onset minus {side} peak')
    x=np.asarray(rows,float);limit=float(np.nanmax(np.abs(x)))
    fig,ax=plt.subplots(figsize=(15,7));im=ax.imshow(np.ma.masked_invalid(x),vmin=-limit,vmax=limit,cmap='RdBu',aspect='auto')
    ax.set_xticks(range(16),feat,rotation=48,ha='right',fontsize=9);ax.set_yticks(range(len(labels)),labels,fontsize=9)
    ax.set_title('Which frozen head-2 contributions favor the first error over a competing peak?\nPositive favors onset; negative favors competitor; PB later steps are unlabelled',fontsize=12)
    fig.colorbar(im,ax=ax,label='Mean weighted contribution difference',shrink=.8);fig.tight_layout()
    fig.savefig(HERE/'head2_peak_competition_contributions.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()

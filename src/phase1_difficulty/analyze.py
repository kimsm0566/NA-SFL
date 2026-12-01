"""Pre-update difficulty, within-batch selection diagnostics; no SD decisions."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METHODS=('aux_a_ce','aux_a_entropy','aux_b_ce','aux_b_entropy')

def rank_top(scores,ids,k):
    scores=np.asarray(scores)
    if not np.isfinite(scores).all():raise ValueError('nonfinite score')
    return np.lexsort((np.asarray(ids),-scores))[:k]

def rho(x,y):
    x,y=np.asarray(x),np.asarray(y)
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return None
    value=float(spearmanr(x,y).statistic)
    return value if np.isfinite(value) else None

def overlap(hard,selected):return len(set(hard)&set(selected))

def batch_probe(g,repeats=100):
    n=len(g);k=math.ceil(.2*n);ids=g.sample_id.to_numpy()
    hard=rank_top(g.server_ce.to_numpy(),ids,k)
    rid,cid,bid=int(g['round'].iloc[0]),int(g.client_id.iloc[0]),int(g.local_batch_index.iloc[0])
    digest=hashlib.sha256(f'42:random_difficulty_probe:{rid}:{cid}:{bid}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(digest[:8],'little'))
    rand=np.asarray([overlap(hard,rng.choice(n,k,replace=False)) for _ in range(repeats)])
    item=dict(round=rid,client_id=cid,local_batch_index=bid,n=n,k=k,random_hits=rand,
        random_expected_recall=k/n)
    for method in METHODS:item[method+'_hits']=overlap(hard,rank_top(g[method].to_numpy(),ids,k))
    for aux in ('aux_a','aux_b'):item[aux+'_rho']=rho(g[aux+'_ce'],g.server_ce)
    return item

def recall_group(batch_rows,method):
    total=sum(r['k'] for r in batch_rows)
    if method=='random':
        values=sum((r['random_hits'] for r in batch_rows),np.zeros(100))/total
        return float(values.mean()),float(values.std(ddof=1))
    return sum(r[method+'_hits'] for r in batch_rows)/total,None

def metric(g,batch_rows,aux,scope,**identity):
    prefix='aux_a' if aux=='A' else 'aux_b'
    prediction=g[prefix+'_prediction'].to_numpy();server=g.server_prediction.to_numpy();label=g.label.to_numpy()
    confident=g[prefix+'_confidence'].to_numpy()>=.9
    low=g[prefix+'_low_entropy'].to_numpy().astype(bool)
    values=[r[prefix+'_rho'] for r in batch_rows if r[prefix+'_rho'] is not None]
    return dict(seed=42,scope=scope,auxiliary_type=aux,**identity,samples=len(g),
        local_accuracy=float((prediction==label).mean()*100),server_online_accuracy=float((server==label).mean()*100),
        local_ce=float(g[prefix+'_ce'].mean()),server_ce=float(g.server_ce.mean()),
        local_entropy=float(g[prefix+'_entropy'].mean()),local_confidence=float(g[prefix+'_confidence'].mean()),
        ce_spearman_pooled=rho(g[prefix+'_ce'],g.server_ce),
        ce_spearman_mean_within_minibatch=float(np.mean(values)) if values else None,
        ce_spearman_valid_minibatches=len(values),
        hard_recall_ce=recall_group(batch_rows,prefix+'_ce')[0],
        hard_recall_entropy=recall_group(batch_rows,prefix+'_entropy')[0],
        hard_recall_random_mean=recall_group(batch_rows,'random')[0],
        hard_recall_random_std=recall_group(batch_rows,'random')[1],
        local_correct_server_wrong=float(((prediction==label)&(server!=label)).mean()),
        local_wrong_server_correct=float(((prediction!=label)&(server==label)).mean()),
        low_entropy_count=int(low.sum()),low_entropy_error_rate=float((prediction[low]!=label[low]).mean()) if low.any() else None,
        high_confidence_count=int(confident.sum()),
        high_confidence_error_rate=float((prediction[confident]!=label[confident]).mean()) if confident.any() else None,
        high_confidence_wrong_fraction=float((confident&(prediction!=label)).mean()))

def analyze(out):
    out=Path(out);df=pd.read_csv(out/'sample_difficulty_probe.csv')
    required=['seed','round','client_id','local_batch_index','sample_id','label']
    assert all(k in df for k in required) and df.seed.eq(42).all()
    assert not df.duplicated(['round','client_id','sample_id']).any()
    for aux in ('aux_a','aux_b'):df[aux+'_low_entropy']=False
    batches=[]
    for _,g in df.groupby(['round','client_id','local_batch_index'],sort=True):
        batches.append(batch_probe(g))
        k=math.ceil(.2*len(g))
        for aux in ('aux_a','aux_b'):
            chosen=rank_top(-g[aux+'_entropy'].to_numpy(),g.sample_id.to_numpy(),k)
            df.loc[g.index[chosen],aux+'_low_entropy']=True
    assert sum(r['n'] for r in batches)==len(df)
    byround=[];byclient=[];client_round=[];hard=[]
    for rid,g in df.groupby('round',sort=True):
        own=[r for r in batches if r['round']==rid]
        for aux in ('A','B'):byround.append(metric(g,own,aux,'round',round=int(rid)))
        for cid,h in g.groupby('client_id',sort=True):
            sub=[r for r in own if r['client_id']==cid]
            for aux in ('A','B'):client_round.append(metric(h,sub,aux,'client_round',round=int(rid),client_id=int(cid)))
            for method in ('random',*METHODS):
                value,std=recall_group(sub,method)
                hard.append(dict(seed=42,round=int(rid),client_id=int(cid),scope='client_round',auxiliary_type=method,
                    recall=value,random_repeat_std=std,random_repeats=100 if method=='random' else 0,
                    hard_samples=sum(r['k'] for r in sub),samples=sum(r['n'] for r in sub)))
        for method in ('random',*METHODS):
            value,std=recall_group(own,method)
            hard.append(dict(seed=42,round=int(rid),client_id=-1,scope='round',auxiliary_type=method,
                recall=value,random_repeat_std=std,random_repeats=100 if method=='random' else 0,
                hard_samples=sum(r['k'] for r in own),samples=sum(r['n'] for r in own)))
    for cid,g in df.groupby('client_id',sort=True):
        own=[r for r in batches if r['client_id']==cid]
        for aux in ('A','B'):byclient.append(metric(g,own,aux,'client',client_id=int(cid)))
    pooled=[metric(df,batches,aux,'all_visits') for aux in ('A','B')]
    calibration=[]
    partition=json.loads((out/'partition.json').read_text())['metadata']['clients']
    for (cid,label),g in df.groupby(['client_id','label'],sort=True):
        truth=g.label.to_numpy()
        for aux in ('A','B'):
            p='aux_a' if aux=='A' else 'aux_b';pred=g[p+'_prediction'].to_numpy();conf=g[p+'_confidence'].to_numpy()>=.9
            low=g[p+'_low_entropy'].to_numpy().astype(bool)
            calibration.append(dict(seed=42,client_id=int(cid),label=int(label),auxiliary_type=aux,visits=len(g),
                local_class_fraction=partition[int(cid)]['class_counts'][int(label)]/3000,
                local_accuracy=float((pred==truth).mean()*100),server_accuracy=float((g.server_prediction.to_numpy()==truth).mean()*100),
                low_entropy_visits=int(low.sum()),low_entropy_error_rate=float((pred[low]!=truth[low]).mean()) if low.any() else None,
                high_confidence_visits=int(conf.sum()),high_confidence_error_rate=float((pred[conf]!=truth[conf]).mean()) if conf.any() else None,
                high_confidence_wrong_fraction=float((conf&(pred!=truth)).mean())))
    pd.DataFrame(byround).to_csv(out/'auxiliary_metrics_per_round.csv',index=False)
    pd.DataFrame(byclient).to_csv(out/'auxiliary_metrics_per_client.csv',index=False)
    pd.DataFrame(client_round).to_csv(out/'auxiliary_metrics_per_client_round.csv',index=False)
    pd.DataFrame(hard).to_csv(out/'hard_sample_recall.csv',index=False)
    pd.DataFrame(calibration).to_csv(out/'overconfidence_per_client_class.csv',index=False)
    # Exact pre-update raw logits remain available; rank/score calculations use
    # all visits. Scatter downsampling changes visualization only.
    full_logits=0
    for path in sorted((out/'logits').glob('*.npz')):
        with np.load(path) as block:
            n=len(block['label']);assert all(block[k+'_logits'].shape==(n,10) for k in ('A','B','S'));full_logits+=n
    assert full_logits==len(df)
    gradient=pd.read_csv(out/'gradient_alignment.csv') if (out/'gradient_alignment.csv').exists() else pd.DataFrame()
    gradient_summary=[]
    if len(gradient):
        for (aux,scope),g in gradient.groupby(['auxiliary_type','scope']):
            valid=g.cosine.dropna()
            gradient_summary.append(dict(auxiliary_type=aux,scope=scope,rows=len(g),valid_rows=len(valid),
                mean_cosine=float(valid.mean()) if len(valid) else None,negative_cosine_ratio=float((valid<0).mean()) if len(valid) else None,
                median_norm_ratio=float(g.norm_ratio.median())))
    summary=dict(status='analyzed',seed=42,rounds=int(df['round'].max()),samples=len(df),minibatches=len(batches),
        all_visit_metrics=pooled,gradient=gradient_summary,
        hard_recall_random_expected=sum(r['k']*r['random_expected_recall'] for r in batches)/sum(r['k'] for r in batches),
        random_repeats=100,topk_policy='ceil(0.2*actual_batch_size); stable sample-ID tie break, each minibatch separately',
        low_entropy='bottom ceil(20%*B) within minibatch',overconfidence='confidence>=0.9',
        same_sd_pre_update_logits_verified=True,diagnostic_selection_only=True,sd_selection_applied=False,
        inference_limits='single seed; repeated sample visits and BN-coupled gradient slices; pooled correlation may be confounded by client or training time')
    render(out,df,pd.DataFrame(byround),pd.DataFrame(byclient),pd.DataFrame(hard),gradient)
    (out/'difficulty_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return summary

def render(out,df,rounds,clients,hard,gradient):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hard=hard[hard.scope=='round']
    plots=out/'difficulty_plots';plots.mkdir(exist_ok=True)
    manifest={}
    def save(fig,name):
        fig.tight_layout();manifest[name]={}
        for ext in ('png','pdf'):
            path=plots/f'{name}.{ext}';fig.savefig(path,dpi=170)
            manifest[name][ext]=dict(path=str(path.relative_to(out)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    for aux in ('A','B'):
        own=rounds[rounds.auxiliary_type==aux];ax.plot(own['round'],own.local_accuracy,label='Aux '+aux+' online')
    server=rounds[rounds.auxiliary_type=='A'];ax.plot(server['round'],server.server_online_accuracy,label='Server online')
    train=pd.read_csv(out/'training_accuracy.csv');ax.plot(train['round'],train.server_test_accuracy,'--',label='Global Client+Server Test')
    ax.set(xlabel='Round',ylabel='Accuracy (%)',title='Phase1 | online pre-update heads versus separate official Test');ax.legend();ax.grid(alpha=.2);save(fig,'accuracy_vs_round_aux_server')
    fig,ax=plt.subplots(figsize=(9,5))
    for aux,color in (('A','#2878b5'),('B','#d57b16')):
        own=rounds[rounds.auxiliary_type==aux]
        ax.plot(own['round'],own.ce_spearman_mean_within_minibatch,color=color,label=aux+' mean within-minibatch rho')
        ax.plot(own['round'],own.ce_spearman_pooled,color=color,linestyle='--',alpha=.65,label=aux+' round-pooled rho')
    ax.axhline(0,color='grey',linewidth=.8);ax.set(xlabel='Round',ylabel='CE Spearman rho',title='Within-minibatch versus pooled difficulty correlation');ax.legend();ax.grid(alpha=.2);save(fig,'spearman_vs_round')
    fig,ax=plt.subplots(figsize=(9,5))
    for name,g in hard.groupby('auxiliary_type',sort=False):
        ax.plot(g['round'],g.recall,label=name)
        if name=='random':ax.fill_between(g['round'],g.recall-g.random_repeat_std,g.recall+g.random_repeat_std,alpha=.2)
    ax.set(xlabel='Round',ylabel='Recall (fraction)',title='Server hard-sample Recall@20% | selection within each minibatch');ax.legend();ax.grid(alpha=.2);save(fig,'hard_recall_vs_round')
    sample=df.sample(n=min(8000,len(df)),random_state=42)
    for aux in ('aux_a','aux_b'):
        for kind in ('ce','entropy'):
            fig,ax=plt.subplots(figsize=(6,5))
            x=np.log1p(sample[aux+'_ce']) if kind=='ce' else sample[aux+'_entropy']
            ax.scatter(x,np.log1p(sample.server_ce),s=3,alpha=.18,rasterized=True)
            ax.set(xlabel=aux+(' CE (log1p)' if kind=='ce' else ' entropy'),ylabel='Server CE (log1p)',title=f'{aux}: aligned pre-update visits | viz n={len(sample)}')
            save(fig,f'{aux}_{kind}_vs_server_ce')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,scope in zip(axes,('mean_CE_cut_gradient_slice_BN_coupled','whole_batch_mean_CE_cut_gradient')):
        if len(gradient):
            for aux in ('A','B'):
                g=gradient[(gradient.auxiliary_type==aux)&(gradient.scope==scope)]
                ax.hist(g.cosine.dropna(),bins=np.linspace(-1,1,41),alpha=.5,label='Aux '+aux)
        ax.set(xlabel='Cosine with Server cut gradient',ylabel='Count',title='BN-coupled slices' if 'slice' in scope else 'Whole batch gradient');ax.legend()
    save(fig,'gradient_cosine_distribution')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(10);width=.18
    for index,(aux,key) in enumerate((('A','hard_recall_ce'),('A','hard_recall_entropy'),('B','hard_recall_ce'),('B','hard_recall_entropy'))):
        g=clients[clients.auxiliary_type==aux].sort_values('client_id');ax.bar(x+(index-1.5)*width,g[key],width,label=aux+' '+key.replace('hard_recall_',''))
    g=clients[clients.auxiliary_type=='A'].sort_values('client_id');ax.errorbar(x,g.hard_recall_random_mean,yerr=g.hard_recall_random_std,fmt='k.',label='Random mean +/- SD')
    ax.set(xticks=x,xlabel='Client ID',ylabel='Recall (fraction)',title='Per-client Server hard-sample recall');ax.legend(ncol=3);save(fig,'client_hard_recall')
    (plots/'manifest.json').write_text(json.dumps(dict(artifacts=manifest,scatter_visualized_visits=len(sample),
        all_sample_statistics_computed=True,phase1_no_tta_or_transmission_selection=True),indent=2)+'\n')

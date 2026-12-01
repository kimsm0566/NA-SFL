"""Phase A/B reports, class diagnostics and exact first / stable3 TTA."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={'B0':'Full SD','B1':'C only','B2':'D1 only','MAX':'MAX(C,D1), reused','CAP15':'Slow cap15%','CAP10':'Slow cap10%'}
COLORS=dict(zip(LABELS,['#888888','#367bb8','#d79331','#8870ba','#329d7b','#c25253']))
def tta(a,target,stable=1):
    ok=a.server_test_accuracy.to_numpy()>=target
    for i in range(len(ok)-stable+1):
        if ok[i:i+stable].all():
            return dict(reached=True,round=int(a.iloc[i]['round']),virtual_s=float(a.iloc[i].cumulative_training_fedavg_s),confirmation_round=int(a.iloc[i+stable-1]['round']))
    return dict(reached=False,round=None,virtual_s=None,confirmation_round=None)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def report(folder):
    folder=Path(folder);out=folder/'comparison';out.mkdir();plots=out/'plots';plots.mkdir();artifacts={};summaries=[];tta_rows=[];frames={};systems={};client={};tx={};class_rows=[]
    for k in LABELS:
        root=folder/k
        a=pd.read_csv(root/'training_accuracy.csv',float_precision='round_trip');c=pd.read_csv(root/'controller_rounds.csv',float_precision='round_trip');s=pd.read_csv(root/'system_rounds.csv',float_precision='round_trip');t=pd.read_csv(root/'sd_transmission_per_round.csv',float_precision='round_trip')
        frames[k]=a;client[k]=c;systems[k]=s;tx[k]=t
        idle=c.groupby('round').round_end_sync_wait.mean();s['mean_sync_idle_s']=idle.reindex(s['round']).to_numpy()
        s['sync_idle_fraction']=s.mean_sync_idle_s/s.round_completion_time
        s['mean_client_completion_s']=c.groupby('round').client_completion_time.mean().reindex(s['round']).to_numpy()
        s['max_median_ratio']=s.round_completion_time/c.groupby('round').client_completion_time.median().reindex(s['round']).to_numpy()
        last=s.tail(min(20,len(s)));lastc=c[c['round'].isin(last['round'])]
        summaries.append(dict(method=k,rounds=len(a),reused=k=='MAX',final_accuracy=float(a.server_test_accuracy.iloc[-1]),best_accuracy=float(a.server_test_accuracy.max()),
            last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),last20_accuracy=float(a.server_test_accuracy.tail(20).mean()),virtual_s=float(a.cumulative_training_fedavg_s.iloc[-1]),
            total_sd_GB=float(t.sd_upload_bytes.sum()/1e9),gradient_GB=float(t.gradient_download_bytes.sum()/1e9),mean_training_round_s=float(s.round_completion_time.mean()),
            mean_total_round_s=float((s.round_completion_time+s.model_upload_time+s.model_broadcast_time+s.fedavg_time).mean()),
            last20_training_round_s=float(last.round_completion_time.mean()),last20_completion_gap_s=float(last.completion_gap.mean()),
            last20_client_sync_idle_s=float(lastc.round_end_sync_wait.mean()),last20_sync_idle_ratio=float(lastc.round_end_sync_wait.sum()/(10*last.round_completion_time.sum())),
            mean_queue_jobs=float((s.mean_waiting_jobs*s.round_completion_time).sum()/s.round_completion_time.sum()),class_test_measured=(root/'test_class_accuracy.csv').exists()))
        for target in (50,60,65,70):
            for stable in (1,3):tta_rows.append(dict(method=k,target=target,stable_rounds=stable,**tta(a,target,stable)))
        if (root/'test_class_accuracy.csv').exists():
            cl=pd.read_csv(root/'test_class_accuracy.csv');cl['method']=k;class_rows.append(cl)
    summary=pd.DataFrame(summaries);summary.to_csv(out/'summary.csv',index=False)
    td=pd.DataFrame(tta_rows);td.to_csv(out/'tta.csv',index=False)
    if class_rows:pd.concat(class_rows).to_csv(out/'test_class_accuracy.csv',index=False)
    tierrows=[];contrib=[]
    for k,c in client.items():
        t=tx[k];s=systems[k]
        for rid,own in c.groupby('round'):
            for tier,ids in [('slow',[0,1,2]),('medium',[3,4,5,6]),('fast',[7,8,9])]:
                g=own[own.client_id.isin(ids)]
                tierrows.append(dict(method=k,round=int(rid),tier=tier,completion_s=float(g.client_completion_time.mean()),sync_idle_s=float(g.round_end_sync_wait.mean()),
                    sd_GB=float(g.sd_upload_bytes.sum()/1e9),selected_samples=int(g.selected_sd_count.sum())))
            cid=int(own.loc[own.client_completion_time.idxmax(),'client_id']);contrib.append(dict(method=k,round=int(rid),slowest_client=cid,max_median_ratio=float(own.client_completion_time.max()/own.client_completion_time.median())))
    tiers=pd.DataFrame(tierrows);tiers.to_csv(out/'tier_metrics.csv',index=False);pd.DataFrame(contrib).to_csv(out/'straggler_frequency.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            p=plots/(name+'.'+ext);fig.savefig(p,dpi=155,bbox_inches='tight');artifacts[p.name]=sha(p)
        plt.close(fig)
    for name,collection,y,x,label in [
        ('accuracy_vs_round',frames,'server_test_accuracy','round','Test accuracy (%)'),
        ('accuracy_vs_time',frames,'server_test_accuracy','cumulative_training_fedavg_s','Test accuracy (%)'),
        ('round_time_vs_round',systems,'round_completion_time','round','Virtual training-round seconds; model exchange separate'),
        ('sync_idle_vs_round',systems,'sync_idle_fraction','round','Synchronization idle fraction'),
        ('sd_upload_vs_round',tx,'sd_upload_bytes','round','SD upload (GB / round)')]:
        fig,ax=plt.subplots(figsize=(11,5.5))
        for k,d in collection.items():
            yv=d[y]/1e9 if y=='sd_upload_bytes' else d[y]
            ax.plot(d[x],yv,label=LABELS[k],color=COLORS[k],lw=1.7)
        ax.set(xlabel='Round' if x=='round' else 'Cumulative virtual training + aggregation + model transfer seconds',ylabel=label,title='Phase A/B | seed42; same initial model, partition and network trace');ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2);save(fig,name)
    fig,ax=plt.subplots(figsize=(10,5))
    for k,t in tx.items():ax.plot(t['round'],t.sd_upload_bytes.cumsum()/1e9,label=LABELS[k],color=COLORS[k])
    ax.set(xlabel='Round',ylabel='Cumulative SD upload (GB)');ax.grid(alpha=.2);ax.legend(fontsize=8);save(fig,'cumulative_sd_upload')
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for ax,k in zip(axes.flat,LABELS):
        for tier in ('slow','medium','fast'):
            own=tiers[(tiers.method==k)&(tiers.tier==tier)];ax.plot(own['round'],own.completion_s,label=tier)
        ax.set(title=LABELS[k],xlabel='Round',ylabel='Mean Client completion (virtual s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    save(fig,'completion_by_network_tier')
    fig,axes=plt.subplots(2,3,figsize=(15,7),sharex=True,sharey=True)
    for ax,k in zip(axes.flat,LABELS):
        m=client[k].pivot(index='client_id',columns='round',values='r_i');im=ax.imshow(m,aspect='auto',origin='lower',vmin=.1,vmax=1.,extent=[.5,len(m.columns)+.5,-.5,9.5],cmap='viridis');ax.set(title=LABELS[k],xlabel='Round',ylabel='Client')
    fig.subplots_adjust(right=.9);fig.colorbar(im,ax=list(axes.flat),label='Applied final ratio',fraction=.02,pad=.02);save(fig,'applied_budget_heatmap')
    for stable in (1,3):
        fig,axes=plt.subplots(1,4,figsize=(16,4.8))
        for ax,target in zip(axes,(50,60,65,70)):
            own=td[(td.target==target)&(td.stable_rounds==stable)].set_index('method').reindex(LABELS)
            vals=own.virtual_s.to_numpy(float);ax.bar(range(len(LABELS)),np.nan_to_num(vals,nan=0.),color=list(COLORS.values()))
            for i,v in enumerate(vals):
                if not np.isfinite(v):ax.text(i,0,'NR',ha='center',va='bottom',fontsize=9)
            ax.set(title=str(target)+'%',xticks=range(len(LABELS)),xticklabels=list(LABELS),ylabel='Virtual seconds');ax.tick_params(axis='x',rotation=45)
        fig.suptitle('First TTA' if stable==1 else 'Stable3 TTA: time at first round of qualifying3-round window');save(fig,'tta_first' if stable==1 else 'tta_stable3')
    if class_rows:
        fig,ax=plt.subplots(figsize=(11,5))
        for k in LABELS:
            own=pd.concat(class_rows);own=own[own.method==k]
            if not len(own):continue
            own=own[own['round']>max(0,int(own['round'].max())-20)]
            z=own.groupby('class_id').accuracy.mean();ax.plot(z.index,z,label=LABELS[k],marker='o',color=COLORS[k])
        ax.set(xlabel='CIFAR10 class ID',ylabel='Last20 Test accuracy (%)',title='Class diagnostics; reused MAX has no saved class Test records');ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,'last20_class_accuracy')
    review=dict(status='passed',summary=summaries,tta=tta_rows,artifacts=artifacts,
        stable_definition='First start time of >=3 consecutive rounds above target; confirmation later; never substitute third-round time',
        scope='seed42 only; E1 diagnostic fixed slow IDs; E2/E3 not executed; MAX reused without retraining',
        limitation='MAX official class-wise Test not recorded previously and no checkpoint saved: unmeasured; cannot reconstruct from training Aux logs',
        time_scope='primary virtual training+aggregation+model exchange; Client-composition horizon excludes aggregation/model exchange',
        input_sha256={str(p):sha(p) for root in (folder/k for k in LABELS) for p in (root/'training_accuracy.csv',root/'controller_rounds.csv',root/'system_rounds.csv',root/'sd_transmission_per_round.csv')})
    (out/'report.json').write_text(json.dumps(review,indent=2,allow_nan=False))
    print(json.dumps(summaries,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);report(p.parse_args().folder)

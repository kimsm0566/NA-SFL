"""Compare only the four fresh Phase2 policies; no virtual communication time."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from phase2_selective.selection import MODES

LABELS=dict(full='A Full SD',random='B Random20%',entropy='C Entropy20%',local_ce='D Local CE20%')
COLORS=dict(full='#3b6fb6',random='#808080',entropy='#e49b24',local_ce='#d64848')

def report(folder):
    folder=Path(folder);out=folder/'comparison';out.mkdir(exist_ok=False)
    accuracy={m:pd.read_csv(folder/m/'training_accuracy.csv') for m in MODES}
    transmission={m:pd.read_csv(folder/m/'sd_transmission_per_round.csv') for m in MODES}
    sampling={m:pd.read_csv(folder/m/'sampling_metrics.csv') for m in MODES}
    rows=[]
    for mode in MODES:
        a=accuracy[mode];t=transmission[mode];partial=a[a['round']>=2]
        clients=pd.read_csv(folder/mode/'sd_transmission_per_client.csv')
        rows.append(dict(seed=42,mode=mode,label=LABELS[mode],rounds=len(a),final_accuracy=float(a.server_test_accuracy.iloc[-1]),
            best_accuracy=float(a.server_test_accuracy.max()),best_round=int(a.loc[a.server_test_accuracy.idxmax(),'round']),
            last5_accuracy=float(a.server_test_accuracy.tail(5).mean()),last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),
            final_test_loss=float(a.test_loss.iloc[-1]),mean_selected_server_ce=float(np.average(a.train_server_selected_ce,weights=a.server_samples)),
            original_visits=int(t.original_samples.sum()),server_samples=int(t.selected_samples.sum()),
            sd_upload_bytes=int(t.sd_upload_bytes.sum()),gradient_download_bytes=int(t.gradient_download_bytes.sum()),
            model_upload_bytes=int(t.model_upload_bytes.sum()),model_broadcast_bytes=int(t.model_broadcast_bytes.sum()),
            actual_sd_ratio=float(t.selected_samples.sum()/t.original_samples.sum()),
            reduction_vs_full=float(1-t.selected_samples.sum()/t.original_samples.sum()),
            post_warmup_sd_ratio=float(partial.server_samples.sum()/partial.original_samples.sum()),
            server_steps=int(t.server_jobs.sum()),client_steps=int(t.client_steps.sum()),
            training_fedavg_actual_s=float(a.cumulative_training_fedavg_s.iloc[-1]),
            auxiliary_final_accuracy=float(a.auxiliary_accuracy.iloc[-1])))
    table=pd.DataFrame(rows);table.to_csv(out/'experiment_comparison.csv',index=False)
    full=table[table['mode']=='full'].iloc[0]
    for key in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy'):
        table[key+'_delta_vs_full_pp']=table[key]-float(full[key])
    table.to_csv(out/'experiment_comparison.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=out/'plots';plots.mkdir();artifacts={}
    def save(fig,name):
        if name!='class_selection_distribution':fig.tight_layout()
        artifacts[name]={}
        for ext in ('png','pdf'):
            path=plots/f'{name}.{ext}';fig.savefig(path,dpi=170)
            artifacts[name][ext]=dict(path=str(path.relative_to(out)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        plt.close(fig)
    for column,name,title,ylabel in (
        ('server_test_accuracy','accuracy_vs_round','Global Test | full evaluation, Phase2 policies','Test accuracy (%)'),
        ('test_loss','test_loss_vs_round','Global Test loss | full evaluation','Mean CE'),
        ('auxiliary_accuracy','auxiliary_accuracy_vs_round','Auxiliary online accuracy | full local batches','Accuracy (%)')):
        fig,ax=plt.subplots(figsize=(9,5))
        for mode,a in accuracy.items():ax.plot(a['round'],a[column],label=LABELS[mode],color=COLORS[mode],marker='.',markersize=4)
        ax.axvline(1.5,color='k',linestyle=':',alpha=.4,label='R1 full warm-up')
        ax.set(xlabel='Round',ylabel=ylabel,title=title);ax.grid(alpha=.2);ax.legend();save(fig,name)
    fig,ax=plt.subplots(figsize=(9,5))
    for mode,t in transmission.items():ax.plot(t['round'],t.sd_upload_bytes/1e9,label=LABELS[mode],color=COLORS[mode],marker='.',markersize=4)
    ax.set(xlabel='Round',ylabel='SD payload (GB, decimal)',title='Actual SD tensor bytes | Gradient bytes equal; model exchange separate')
    ax.grid(alpha=.2);ax.legend();save(fig,'sd_upload_bytes_vs_round')
    fig,ax=plt.subplots(figsize=(9,5))
    for mode,s in sampling.items():
        own=s.groupby('round',as_index=False).selected_ce.mean()
        ax.plot(own['round'],own.selected_ce,label=LABELS[mode],color=COLORS[mode])
    ax.set(xlabel='Round',ylabel='Pre-step Local CE',title='Selected SD Local CE | policy-dependent sample populations');ax.grid(alpha=.2);ax.legend();save(fig,'selected_local_ce_vs_round')
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,mode in zip(axes,('random','entropy','local_ce')):
        classes=pd.read_csv(folder/mode/'selected_class_distribution.csv');classes=classes[classes['round']>=2]
        grouped=classes.groupby(['client_id','label'])[['full_count','selected_count']].sum()
        values=(grouped.selected_count/grouped.full_count.replace(0,np.nan)).unstack('label').reindex(index=range(10),columns=range(10)).to_numpy()
        im=ax.imshow(np.ma.masked_invalid(values),vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set(xticks=range(10),yticks=range(10),xlabel='Class',title=LABELS[mode])
    axes[0].set_ylabel('Client ID');fig.colorbar(im,ax=axes.ravel().tolist(),label='Selected / available class visits, R2 onward',fraction=.025,pad=.025)
    # Explicit subplot spacing avoids colorbar/tight_layout overlap.
    fig.subplots_adjust(right=.88,wspace=.2);save(fig,'class_selection_distribution')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(10);width=.2
    for i,mode in enumerate(MODES):
        t=pd.read_csv(folder/mode/'sd_transmission_per_client.csv').sort_values('client_id')
        ax.bar(x+(i-1.5)*width,t.selected_samples,width,label=LABELS[mode],color=COLORS[mode])
    ax.set(xticks=x,xlabel='Client ID',ylabel='Transmitted SD samples',title='Actual transmitted SD counts | R1 warm-up included');ax.legend();save(fig,'client_sd_counts')
    fig,ax=plt.subplots(figsize=(10,5));x=np.arange(4);width=.25
    for i,(col,label) in enumerate((('final_accuracy','Final'),('best_accuracy','Best'),('last10_accuracy','Last10 mean'))):
        ax.bar(x+(i-1)*width,table[col],width,label=label)
    ax.set(xticks=x,xticklabels=[LABELS[m] for m in MODES],ylabel='Global Test accuracy (%)',title='Single-seed20R accuracy | descriptive comparison');ax.legend();save(fig,'accuracy_summary')
    fig,ax=plt.subplots(figsize=(9,5))
    for mode,a in accuracy.items():ax.plot(a.cumulative_training_fedavg_s,a.server_test_accuracy,label=LABELS[mode],color=COLORS[mode])
    ax.set(xlabel='Actual shared-GPU training + FedAvg (s)',ylabel='Global Test accuracy (%)',title='Repository reference plot | Phase2 does not evaluate TTA');ax.legend();ax.grid(alpha=.2);save(fig,'accuracy_vs_actual_time_reference')
    summary=dict(status='completed',seed=42,conditions=table.to_dict('records'),tta_evaluated=False,
        phase1_accuracy_reference='Different live FCFS trajectory; Phase2 Full is the matched baseline',
        server_train_ce_scope='selected samples only; population differs by policy',
        hard_sample_recall='not measured; no full-batch Server oracle',
        interpretations='single seed; reduced Server batch also changes Server BN; not statistical significance',
        artifacts=artifacts)
    (out/'comparison.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(table[['mode','rounds','final_accuracy','best_accuracy','last10_accuracy','server_samples','sd_upload_bytes']].to_string(index=False),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',required=True);args=p.parse_args();report(args.folder)

from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(folder,n):
    out=folder/'comparison';out.mkdir(exist_ok=False)
    root=folder.parent
    baseline=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')/('smoke' if n==3 else 'main')/'seed42/A2'
    runs={'Residual':baseline,**{m:folder/'seed42'/m for m in ['MLP128','Linear']}}
    frames={};summary=[];tta=[];entropy=[];clientrows=[];classrows=[];memories=[];budgets=[]
    for method,run in runs.items():
        a=pd.read_csv(run/'training_accuracy.csv',float_precision='round_trip');frames[method]=a
        tx=pd.read_csv(run/'sd_transmission_per_round.csv');sy=pd.read_csv(run/'system_rounds.csv')
        cb=pd.read_csv(run/'controller_rounds.csv');cb['method']=method
        budgets.append(cb[['method','round','client_id','network_tier','c_proposed_budget','d1_proposed_budget','final_applied_budget','effective_ratio']])
        if method!='Residual':
            mem=json.loads((run/'auxiliary_memory.json').read_text())
            memories.extend(dict(method=method,**r,combined_GPU_peak_bytes=mem['peak_GPU_allocated_bytes_all_models']) for r in mem['clients'])
        summary.append(dict(method=method,rounds=n,final_EE=float(a.early_exit_accuracy.iloc[-1]),
            best_EE=float(a.early_exit_accuracy.max()),last10_EE=float(a.early_exit_accuracy.tail(10).mean()),
            final_full_server=float(a.server_test_accuracy.iloc[-1]),last10_full_server=float(a.server_test_accuracy.tail(10).mean()),
            final_local_only=float(a.local_only_accuracy.iloc[-1]),last10_offload=float(a.server_offloading_ratio.tail(10).mean()),
            last10_server_contribution_pp=float((a.early_exit_accuracy-a.local_only_accuracy).tail(10).mean()),
            virtual_s=float(a.cumulative_training_fedavg_s.iloc[-1]),sd_GB=float(tx.sd_upload_bytes.sum()/1e9),
            gradient_GB=float(tx.gradient_download_bytes.sum()/1e9),last20_round_completion_s=float(sy.round_completion_time.tail(20).mean()),
            last20_sync_idle_s=float(sy.mean_synchronization_idle_s.tail(20).mean())))
        for target in [70,75,80,85]:
            for stable in [1,3]:
                hits=[i for i in range(len(a)-stable+1) if (a.early_exit_accuracy.iloc[i:i+stable]>=target).all()]
                i=hits[0] if hits else None
                tta.append(dict(method=method,target=target,consecutive=stable,round=i+1 if i is not None else None,
                    virtual_s=float(a.cumulative_training_fedavg_s.iloc[i]) if i is not None else None,
                    confirmation_round=i+stable if i is not None else None))
        for rid in range(1,n+1):
            with np.load(run/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
                h=np.clip(x['entropy'].astype(float)/math.log(10),0,1)
                entropy.append(dict(method=method,round=rid,median=float(np.median(h)),p90=float(np.quantile(h,.9)),train_gt_0_5=float((h>.5).mean()),
                    test_offload=float(a.iloc[rid-1].server_offloading_ratio)))
        # Exact per-client EE counters exist for the reused Residual run as well.
        cr=pd.read_csv(run/'early_exit_client_round.csv')
        cr['method']=method;cr['early_exit_accuracy']=100*(cr.accepted_correct+cr.routed_correct)/cr.total
        cr['offloading_ratio']=cr.routed/cr.total;clientrows.append(cr)
        if method!='Residual':
            for rid in range(1,n+1):
                with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
                    aux=x['auxiliary_prediction'];server=x['server_prediction'];y=x['label'];pred=np.where(x['entropy']<=.5,aux,server)
                    for k in range(10):
                        mask=y==k;assert mask.sum()==1000
                        classrows.append(dict(method=method,round=rid,class_id=k,total=1000,
                            EE_correct=int(((pred==y)&mask).sum()),Aux_correct=int(((aux==y)&mask).sum()),Server_correct=int(((server==y)&mask).sum())))
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False);pd.DataFrame(tta).to_csv(out/'tta.csv',index=False)
    pd.DataFrame(entropy).to_csv(out/'entropy_summary.csv',index=False)
    pd.concat(clientrows).to_csv(out/'client_metrics.csv',index=False);pd.DataFrame(classrows).to_csv(out/'class_metrics.csv',index=False)
    pd.DataFrame(memories).to_csv(out/'auxiliary_memory_measured.csv',index=False)
    pd.concat(budgets).to_csv(out/'budgets_by_client_round.csv',index=False)
    colors={'Residual':'#555555','MLP128':'#0072b2','Linear':'#d55e00'}
    def plot(name,ylabel,loader,xfield='round',log=False):
        fig,ax=plt.subplots(figsize=(8.2,4.6))
        for method,run in runs.items():
            d,values=loader(method,run);ax.plot(d[xfield],values,label=method,color=colors[method])
        ax.set(xlabel='Round' if xfield=='round' else 'Virtual training + aggregation (s)',ylabel=ylabel)
        if log:ax.set_yscale('log')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout();save(fig,name)
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=170,bbox_inches='tight')
        plt.close(fig)
    for key in ['early_exit_accuracy','server_test_accuracy','local_only_accuracy','server_offloading_ratio']:
        plot(key+'_vs_round',key,lambda m,r,k=key:(frames[m],frames[m][k]))
    plot('early_exit_accuracy_vs_time','Early-Exit accuracy (%)',lambda m,r:(frames[m],frames[m].early_exit_accuracy),'cumulative_training_fedavg_s')
    for key in ['sd_upload_bytes','actual_sd_ratio']:
        plot(key,key,lambda m,r,k=key:(d:=pd.read_csv(r/'sd_transmission_per_round.csv'),d[k]))
    for key in ['round_completion_time','synchronization_idle_ratio']:
        plot(key,key,lambda m,r,k=key:(d:=pd.read_csv(r/'system_rounds.csv'),d[k]))
    edf=pd.DataFrame(entropy)
    plot('high_entropy_fraction','Training fraction H>0.5',lambda m,r:(d:=edf[edf.method==m],d.train_gt_0_5))
    selected=[rid for rid in [1,5,10,25,50,100] if rid<=n]
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,rid in zip(axs.flat,selected):
        for method,run in runs.items():
            with np.load(run/'auxiliary_samples'/f'round{rid:02d}.npz') as x:h=np.clip(x['entropy'].astype(float)/math.log(10),0,1)
            ax.hist(h,bins=np.linspace(0,1,51),weights=np.full(len(h),1/len(h)),histtype='step',color=colors[method],label=method,log=True)
        ax.axvline(.5,color='black',ls='--',lw=.8);ax.set(title=f'R{rid}',xlabel='Normalized TRAINING entropy',ylabel='Share per bin')
    for ax in list(axs.flat)[len(selected):]:ax.set_visible(False)
    axs.flat[0].legend();fig.tight_layout();save(fig,'training_entropy_distributions')
    fig,axs=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    for ax,rid in zip(axs.flat,selected):
        for method,run in runs.items():
            testfile=run/'test_predictions'/f'round{rid:03d}.npz'
            if method=='Residual':
                diagnostic=Path('/workspace/HSFL/src/results/20261125_a2_aux_server_diagnostic')
                testfile=diagnostic/('smoke' if n==3 else 'main')/'seed42/A2/test_predictions'/f'round{rid:03d}.npz'
                if json.loads((diagnostic/'status.json').read_text())['status']!='completed':continue
            if not testfile.exists():continue
            with np.load(testfile) as x:h=x['entropy']
            ax.hist(h,bins=np.linspace(0,1,51),weights=np.full(len(h),1/len(h)),histtype='step',color=colors[method],label=method,log=True)
        ax.axvline(.5,color='black',ls='--',lw=.8);ax.set(title=f'R{rid}',xlabel='Normalized TEST entropy',ylabel='Share per bin')
    for ax in list(axs.flat)[len(selected):]:ax.set_visible(False)
    axs.flat[0].legend();fig.tight_layout();save(fig,'test_entropy_distributions')
    costs={'Residual':dict(parameters=296714,forward_flops_per_sample=151587338)}
    for m in ['MLP128','Linear']:costs[m]=json.loads((root/'inputs'/f'complexity_{m}.json').read_text())
    fig,axs=plt.subplots(1,2,figsize=(9,4))
    for ax,key,title in zip(axs,['parameters','forward_flops_per_sample'],['Trainable parameters','Forward FLOPs / sample']):
        ax.bar(list(costs),[costs[m][key] for m in costs],color=[colors[m] for m in costs]);ax.set(title=title,yscale='log');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();save(fig,'auxiliary_complexity')
    fig,axs=plt.subplots(2,3,figsize=(12,6.5))
    for col,cr in enumerate(clientrows):
        for row,key in enumerate(['early_exit_accuracy','offloading_ratio']):
            ax=axs[row,col];mat=cr.pivot(index='client_id',columns='round',values=key)
            im=ax.imshow(mat,aspect='auto',vmin=0,vmax=100 if row==0 else 1,origin='lower',extent=(.5,n+.5,-.5,9.5))
            ax.set(title=f'{cr.method.iloc[0]}: {key}',xlabel='Round',ylabel='Client ID');fig.colorbar(im,ax=ax)
    fig.tight_layout();save(fig,'client_accuracy_offloading')
    t=pd.DataFrame(tta)
    fig,axs=plt.subplots(1,2,figsize=(10,4.4))
    for ax,stable in zip(axs,[1,3]):
        for offset,m in enumerate(runs):
            d=t[(t.method==m)&(t.consecutive==stable)]
            xpos=np.arange(4)+(offset-1)*.23
            ax.bar(xpos,pd.to_numeric(d.virtual_s,errors='coerce').to_numpy(dtype=float),width=.23,label=m,color=colors[m])
            for x,v in zip(xpos,d.virtual_s):
                if pd.isna(v):ax.text(x,0,'NR',ha='center',va='bottom',fontsize=8,rotation=90)
        ax.set(title='First TTA' if stable==1 else 'Stable3 TTA (window start)',xticks=range(4),xticklabels=['70%','75%','80%','85%'],ylabel='Virtual seconds');ax.legend(fontsize=8)
    fig.tight_layout();save(fig,'tta_comparison')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(pd.DataFrame(summary).to_string(index=False))


if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]),int(sys.argv[2]))

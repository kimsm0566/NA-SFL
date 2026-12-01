from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nasfl_v2_20261128.config import METHODS,DEFAULTS

def finish(fig,out,name):
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=140)
    plt.close(fig)

def manifest(out):
    result={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='manifest.json'}
    (out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');return result

def tta(frame,method):
    rows=[];acc=frame.server_only_accuracy.to_numpy()
    for target in DEFAULTS['tta_targets']:
        for stable in [1,3]:
            i=next((i for i in range(len(acc)-stable+1) if np.all(acc[i:i+stable]>=target)),None)
            rows.append(dict(method=method,target=target,consecutive=stable,round=int(frame.iloc[i]['round']) if i is not None else None,
                virtual_s=float(frame.iloc[i].virtual_cumulative_time) if i is not None else None,
                confirmation_round=int(frame.iloc[i+stable-1]['round']) if i is not None else None))
    return rows

def timeline(ax,events,title):
    for j in events['jobs']:
        i=j['client_id'];f=j['client_forward_end_s'];bstart=j['download_end_s'] if j['gradient_download_bytes'] else f
        ax.broken_barh([(j['client_forward_start_s'],f-j['client_forward_start_s']),
            (bstart,j['client_backward_s'])],(i-.32,.24),facecolors='tab:blue',alpha=.7)
        ax.broken_barh([(j['upload_start_s'],j['upload_tx_end_s']-j['upload_start_s'])],(i+.02,.22),facecolors='tab:orange')
        if j['download_bytes']:ax.broken_barh([(j['download_start_s'],j['download_end_s']-j['download_start_s'])],(i+.27,.15),facecolors='tab:purple')
        if j['server_samples']:ax.broken_barh([(j['server_start_s'],j['server_compute_s'])],(10-.25,.5),facecolors='tab:green')
    ax.axvspan(events['training_time'],events['round_time'],color='gray',alpha=.2)
    ax.set(yticks=range(11),yticklabels=[f'C{i}' for i in range(10)]+['Server'],xlabel='Virtual round time (s)',title=title)
    ax.grid(axis='x',alpha=.2)

def single(run):
    df=pd.read_csv(run/'round_metrics.csv');c=pd.read_csv(run/'client_metrics.csv');method=str(df.iloc[0]['method'])
    out=run/'figures';out.mkdir(exist_ok=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for col,label in [('server_only_accuracy','Full-Server (primary)'),('local_only_accuracy','Local-only'),('early_exit_accuracy','Early-Exit (diagnostic)')]:
        if df[col].notna().any():ax.plot(df['round'],df[col],label=label)
    ax.set(xlabel='Round',ylabel='Accuracy (%)',title=method);ax.legend();ax.grid(alpha=.2);finish(fig,out,'fig01_accuracy_round')
    fig,ax=plt.subplots(figsize=(9,4.5));ax.plot(df.virtual_cumulative_time,df.server_only_accuracy)
    ax.set(xlabel='Virtual training + aggregation (s)',ylabel='Full-Server accuracy (%)',title=method);ax.grid(alpha=.2);finish(fig,out,'fig02_accuracy_time')
    table=pd.DataFrame(tta(df,method));table.to_csv(out/'tta.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,4.5))
    for stable in [1,3]:
        a=table[table.consecutive==stable];ax.plot(a.target,pd.to_numeric(a.virtual_s,errors='coerce'),marker='o',label='First' if stable==1 else 'Stable3')
    ax.set(xlabel='Target Full-Server accuracy (%)',ylabel='Virtual time (s)',title=method+' | missing point = NR');ax.legend();finish(fig,out,'fig03_tta')
    fig,ax=plt.subplots(figsize=(9,4.5))
    for cid,r in c.groupby('client_id'):ax.plot(r['round'],r.minimum_budget,label=f'C{cid}')
    ax.set(xlabel='Round',ylabel='Minimum budget',ylim=(0,1.05),title=method);ax.legend(ncol=5);finish(fig,out,'fig04_minimum_budget')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(group,r) in zip(axes,c.groupby('network_group',sort=False)):
        mean=r.groupby('round')[['minimum_budget','slack_budget','final_budget']].mean()
        for col in mean:ax.plot(mean.index,mean[col],label=col)
        ax.set(title=group,xlabel='Round',ylim=(0,1.05));ax.legend(fontsize=7)
    finish(fig,out,'fig05_final_slack_budget')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    columns=['total_monitoring_sd','total_hard_sd','total_random_easy_sd'];names=['Monitoring','Hard','Random easy (A2: random remainder)']
    axes[0].stackplot(df['round'],*[df[x] for x in columns],labels=names)
    den=np.maximum(1,df.total_selected_sd.to_numpy());axes[1].stackplot(df['round'],*[df[x].to_numpy()/den for x in columns],labels=names)
    for ax in axes:ax.set_xlabel('Round');ax.legend(fontsize=7)
    axes[0].set_ylabel('Selected sample count');axes[1].set_ylabel('Fraction of selected SD');finish(fig,out,'fig06_sd_composition')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for group,r in c.groupby('network_group'):
        a=r.groupby('round')[['client_completion_time','client_idle_time']].mean()
        axes[0].plot(a.index,a.client_completion_time,label=group);axes[1].plot(a.index,a.client_idle_time,label=group)
    for ax in axes:ax.set_xlabel('Round');ax.legend()
    axes[0].set_ylabel('Client completion (s)');axes[1].set_ylabel('Synchronization idle (s)');finish(fig,out,'fig07_completion_idle')
    fig,ax=plt.subplots(figsize=(10,5))
    for cid,r in c.groupby('client_id'):
        line,=ax.plot(r['round'],r.knowledge_deficit,alpha=.35)
        ax.plot(r['round'],r.ema_knowledge_deficit,color=line.get_color(),label=f'C{cid}')
        for decision,marker in [('decrease','v'),('recover','^')]:
            a=r[r.budget_decision==decision];ax.scatter(a['round'],a.ema_knowledge_deficit,marker=marker,color=line.get_color())
    ax.set(xlabel='Round',ylabel='Monitoring positive CE gap (raw / EMA)',title=method+' | v decrease, ^ recovery');ax.legend(ncol=5);finish(fig,out,'fig08_knowledge_deficit')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for col in ['mean_kd_a2s_loss','mean_kd_s2a_loss']:axes[0].plot(df['round'],df[col],label=col)
    for col in ['cache_hit_rate','kd_s2a_application_ratio']:axes[1].plot(df['round'],df[col],label=col)
    for ax in axes:ax.set_xlabel('Round');ax.legend(fontsize=8)
    axes[0].set_ylabel('Gated KD loss');axes[1].set_ylabel('Fraction of all local samples');finish(fig,out,'fig09_kd_cache')
    fig,axes=plt.subplots(3,1,figsize=(13,12))
    chosen=[1,max(1,len(df)//2),len(df)]
    for ax,rid in zip(axes,chosen):
        events=json.loads((run/'rounds'/f'{rid:03d}'/'events.json').read_text())
        timeline(ax,events,f'{method} R{rid} | blue compute / orange UL / green Server / purple DL / gray aggregation')
    finish(fig,out,'fig10_round_timeline')
    standard=run/'standard_plots';standard.mkdir()
    for old,new in [('fig01_accuracy_round','accuracy_vs_round'),('fig02_accuracy_time','accuracy_vs_time')]:
        import shutil
        for ext in ['png','pdf']:shutil.copyfile(out/(old+'.'+ext),standard/(new+'.'+ext))
    events=json.loads((run/'rounds'/f'{chosen[1]:03d}'/'events.json').read_text())
    fig,ax=plt.subplots(figsize=(13,6));timeline(ax,events,f'{method} representative R{chosen[1]}');finish(fig,standard,'representative_timeline')
    # Exact maximum waiting-queue instant from all modeled jobs, tie departures first.
    best=(0,1,0.,[])
    for rid in range(1,len(df)+1):
        events=json.loads((run/'rounds'/f'{rid:03d}'/'events.json').read_text());sweep=[]
        for j in events['jobs']:
            if j['server_start_s']>j['sd_receive_complete_s']:
                sweep.extend([(j['sd_receive_complete_s'],1),(j['server_start_s'],-1)])
        depth=0
        for t,delta in sorted(sweep):
            depth+=delta
            if depth>best[0]:best=(depth,rid,t,events['jobs'])
    depth,rid,t,jobs=best;waiting=[j for j in jobs if j['sd_receive_complete_s']<=t<j['server_start_s']]
    fig,ax=plt.subplots(figsize=(11,max(3,min(12,2+.25*len(waiting)))))
    if waiting:
        for i,j in enumerate(waiting):ax.barh(i,j['server_start_s']-j['sd_receive_complete_s'],left=j['sd_receive_complete_s'],color='tab:orange')
        ax.set_yticks(range(len(waiting)),[f'C{j["client_id"]} B{j["batch_id"]}' for j in waiting]);ax.axvline(t,color='red',linestyle='--')
    else:ax.text(.5,.5,'No waiting server jobs',ha='center',transform=ax.transAxes)
    ax.set(xlabel='Virtual round time (s)',title=f'{method} maximum queue {depth} | R{rid} | t={t:.6f}s')
    finish(fig,standard,'maximum_waiting_queue');manifest(standard);manifest(out)

def comparison(root,group):
    out=root/group/'comparison';out.mkdir(exist_ok=False);tables=[];summary=[];ttas=[]
    for method in METHODS:
        run=root/group/'seed42'/method;df=pd.read_csv(run/'round_metrics.csv');tables.append(df);last=df.iloc[-1]
        rt=tta(df,method);ttas+=rt
        row=dict(method=method,rounds=len(df),final_server_accuracy=last.server_only_accuracy,last10_server_accuracy=df.server_only_accuracy.tail(10).mean(),
            best_server_accuracy=df.server_only_accuracy.max(),final_local_accuracy=last.local_only_accuracy,final_early_exit_accuracy=last.early_exit_accuracy,
            total_virtual_time=last.virtual_cumulative_time,SD_GB=df.sd_upload_bytes.sum()/1e9,gradient_GB=df.gradient_download_bytes.sum()/1e9)
        for target in [60,70,75]:
            for consecutive in [1,3]:
                result=next(r for r in rt if r['target']==target and r['consecutive']==consecutive)
                row[f'TTA{target}_'+('first' if consecutive==1 else 'stable3')]=result['virtual_s']
        summary.append(row)
    pd.concat(tables).to_csv(out/'all_round_metrics.csv',index=False);pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(ttas).to_csv(out/'tta.csv',index=False)
    for xcol,name in [('round','accuracy_vs_round'),('virtual_cumulative_time','accuracy_vs_time')]:
        fig,ax=plt.subplots(figsize=(11,5))
        for df in tables:ax.plot(df[xcol],df.server_only_accuracy,label=df.iloc[0]['method'])
        ax.set(xlabel='Round' if xcol=='round' else 'Virtual training + aggregation (s)',ylabel='Full-Server accuracy (%)');ax.legend();ax.grid(alpha=.2);finish(fig,out,name)
    manifest(out);print(json.dumps(dict(status='passed',methods=list(METHODS),rounds_each=len(tables[0]),summary=summary),default=float))

if __name__=='__main__':
    import sys
    comparison(Path(sys.argv[1]),sys.argv[2])

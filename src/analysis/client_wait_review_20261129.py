from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

b=Path('/workspace/HSFL/src/results/20261128_nasfl_v2_gpu0')
out=b/'client_wait_analysis_20261129'; out.mkdir(exist_ok=True)
methods=['V2-A0','V2-A2','V2-A3','V2-A4']
data={m:pd.read_csv(b/'main/seed42'/m/'client_metrics.csv') for m in methods}
colors=['#b2182b','#d6604d','#f4a582','#2166ac','#4393c3','#67a9cf','#92c5de','#238b45','#66bd63','#a1d99b']
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(4,3,figsize=(16,13),sharex=True)
for row,m in enumerate(methods):
    d=data[m]
    for cid,g in d.groupby('client_id'):
        for col,(key,scale) in enumerate([('client_idle_time',1),('client_upload_queue_wait',1/24),('server_queue_wait',1000/24)]):
            axes[row,col].plot(g['round'],g[key]*scale,color=colors[cid],lw=1,label=f'C{cid}')
    for col in range(3):axes[row,col].set_ylabel(m+'\n'+('seconds' if col<2 else 'milliseconds'))
    axes[row,0].set_ylim(0,350);axes[row,1].set_ylim(0,190)
for col,title in enumerate(['Synchronization idle / round','Mean upload-queue wait / batch packet','Mean server-queue wait / batch packet']):axes[0,col].set_title(title)
for ax in axes[-1]:ax.set_xlabel('Global round')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=10,bbox_to_anchor=(.5,-.015))
fig.suptitle('Per-client waiting: A0 full | A2 C+random | A3 C+D | A4 C+D+MKD\nC0-2 slow (red), C3-6 medium (blue), C7-9 fast (green). Queue means = sum / 24 packets.',y=1.015)
fig.tight_layout();save(fig,'fig01_client_wait_round')

fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True)
for col,m in enumerate(methods[1:]):
    d=data[m]
    for cid,g in d.groupby('client_id'):
        axes[0,col].plot(g['round'],100*g.final_budget,color=colors[cid],lw=1,label=f'C{cid}')
    axes[0,col].set_title(m+' final budget (each client)');axes[0,col].set_ylim(0,105)
    for group,color in [('slow','#b2182b'),('medium','#2166ac'),('fast','#238b45')]:
        g=d[d.network_group==group].groupby('round')[['minimum_budget','final_budget']].mean()
        axes[1,col].plot(g.index,100*g.minimum_budget,'--',color=color,label=group+' minimum')
        axes[1,col].plot(g.index,100*g.final_budget,color=color,label=group+' final')
        axes[1,col].fill_between(g.index,100*g.minimum_budget,100*g.final_budget,color=color,alpha=.08)
    axes[1,col].set_ylim(0,105);axes[1,col].set_xlabel('Global round')
axes[0,0].set_ylabel('Selected SD (%)');axes[1,0].set_ylabel('Group mean budget (%)')
axes[1,2].legend(fontsize=8,ncol=2,loc='lower left')
fig.suptitle('C controller: minimum (dashed) + slack (shaded) = final (solid)',y=1.01)
fig.tight_layout();save(fig,'fig02_C_budget_slack')

fig,axes=plt.subplots(3,3,figsize=(16,10),sharex=True,sharey=True)
for col,m in enumerate(methods[1:]):
    d=data[m]
    for row,group in enumerate(['slow','medium','fast']):
        g=d[d.network_group==group].groupby('round').sum(numeric_only=True)
        y=[100*g[k]/g.total_local_samples for k in ['monitoring_samples','hard_samples','random_easy_samples']]
        axes[row,col].stackplot(g.index,*y,labels=['Monitoring','Hard H>0.5','Random remainder' if m=='V2-A2' else 'Random easy'],colors=['#7570b3','#d95f02','#1b9e77'],alpha=.85)
        axes[row,col].plot(g.index,100*g.high_entropy_ratio/(3 if group!='medium' else 4),'k--',lw=1,label='All-local high-H ratio')
        axes[row,col].set_title(m+' / '+group);axes[row,col].set_ylim(0,105)
        axes[row,col].legend(fontsize=7,loc='lower left')
    axes[-1,col].set_xlabel('Global round')
for ax in axes[:,0]:ax.set_ylabel('% of all local samples')
fig.suptitle('Selection composition: budget is set by C; D fills monitoring -> hard -> random easy\nA2 uses random remainder, not entropy-based hard/easy selection.',y=1.02)
fig.tight_layout();save(fig,'fig03_D_composition')

rows=[]
for m,d in data.items():
    for cid,g in d[d['round']>80].groupby('client_id'):
        rows.append(dict(method=m,client_id=int(cid),group=g.network_group.iloc[0],idle_s=g.client_idle_time.mean(),completion_s=g.client_completion_time.mean(),upload_queue_mean_packet_s=g.client_upload_queue_wait.mean()/24,server_queue_mean_packet_ms=g.server_queue_wait.mean()*1000/24,minimum_pct=100*g.minimum_budget.mean(),final_pct=100*g.actual_selected_ratio.mean(),monitor_pct=100*g.monitoring_samples.sum()/g.total_local_samples.sum(),hard_pct=100*g.hard_samples.sum()/g.total_local_samples.sum(),random_pct=100*g.random_easy_samples.sum()/g.total_local_samples.sum()))
s=pd.DataFrame(rows);s.to_csv(out/'last20_per_client.csv',index=False)
summary=s.groupby(['method','group']).mean(numeric_only=True).drop(columns='client_id');summary.to_csv(out/'last20_group_summary.csv')
(out/'definitions.json').write_text(json.dumps({'source':'completed client_metrics.csv; no new training or inference','idle':'training drain horizon minus client completion; excludes aggregation; no local compute blockage implied','upload_queue':'sum of packet waits divided by 24 batch packets/client/round; not wall-clock idle','server_queue':'sum of packet waits divided by 24 batch packets/client/round; not wall-clock idle','warning':'overlapping times must not be added; D correctness and learning benefit are different questions; A2 random remainder may include high entropy','rounds':100,'last_window':[81,100]},indent=2))
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.suffix in ['.csv','.png','.pdf','.json'] and p.name!='manifest.json'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(summary.round(4).to_string())
print('OUTPUT',out)

"""Plot completed v2 C rates and D composition; no training or inference."""
from pathlib import Path
import hashlib,json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('/workspace/HSFL/src/results/20261128_nasfl_v2_gpu0')
out=root/'budget_rates_20261129';out.mkdir(exist_ok=True)
methods=['V2-A2','V2-A3','V2-A4']
frames={m:pd.read_csv(root/'main/seed42'/m/'client_metrics.csv') for m in methods}
colors=['#b2182b','#d6604d','#f4a582','#2166ac','#4393c3','#67a9cf','#92c5de','#238b45','#66bd63','#a1d99b']
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
def save(fig,name):
    fig.tight_layout(rect=(0,.055,1,.94))
    for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=170,bbox_inches='tight')
    plt.close(fig)
fig,axs=plt.subplots(3,3,figsize=(15,10),sharex=True,sharey=True)
for row,m in enumerate(methods):
    for cid,g in frames[m].groupby('client_id'):
        for col,k in enumerate(['minimum_budget','slack_budget','actual_selected_ratio']):
            axs[row,col].plot(g['round'],100*g[k],color=colors[cid],label=f'C{cid}',lw=1.2)
    for col in range(3):axs[row,col].set_ylim(-2,103);axs[row,col].set_ylabel(m+'\n% of all local samples')
for col,title in enumerate(['C: minimum budget','C: additional slack budget','C: final transmitted ratio']):axs[0,col].set_title(title)
for ax in axs[-1]:ax.set_xlabel('Global round')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=10,loc='lower center')
fig.suptitle('C controls the round SD budget: minimum + slack = final\nRed C0-2 slow | Blue C3-6 medium | Green C7-9 fast',y=.995)
save(fig,'C_transmission_rates')

fig,axs=plt.subplots(2,3,figsize=(15,7),sharex=True,sharey=True)
for row,m in enumerate(['V2-A3','V2-A4']):
    for cid,g in frames[m].groupby('client_id'):
        for col,k in enumerate(['monitoring_samples','hard_samples','random_easy_samples']):
            axs[row,col].plot(g['round'],100*g[k]/g.total_local_samples,color=colors[cid],label=f'C{cid}',lw=1.2)
    for col in range(3):axs[row,col].set_ylim(-2,103);axs[row,col].set_ylabel(m+'\n% of all local samples')
for col,title in enumerate(['D: random monitoring','D: high-entropy hard (H > 0.5)','D: random easy (H <= 0.5)']):axs[0,col].set_title(title)
for ax in axs[-1]:ax.set_xlabel('Global round')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=10,loc='lower center')
fig.suptitle('D fills the C budget; D has no independent total transmission rate\nEach client: monitoring + hard + random easy = final transmission ratio',y=.995)
save(fig,'D_selection_rates')

allrows=[]
for m,d in frames.items():
    d=d.copy();d['method']=m
    for dest,src in [('D_monitor_ratio','monitoring_samples'),('D_hard_ratio','hard_samples'),('D_random_ratio','random_easy_samples')]:d[dest]=d[src]/d.total_local_samples
    assert ((d.D_monitor_ratio+d.D_hard_ratio+d.D_random_ratio-d.actual_selected_ratio).abs()<1e-10).all()
    allrows.append(d[['method','round','client_id','network_group','minimum_budget','slack_budget','actual_selected_ratio','D_monitor_ratio','D_hard_ratio','D_random_ratio']])
pd.concat(allrows).to_csv(out/'per_client_rates.csv',index=False)
last=pd.concat(allrows);last=last[last['round']>80].groupby(['method','network_group']).mean(numeric_only=True).drop(columns=['round','client_id']);last.to_csv(out/'last20_group_rates.csv')
(out/'review.json').write_text(json.dumps({'status':'passed','rows':3000,'composition_conservation':True,'D_independent_budget':False,'A2_random_field':'random remainder; may include high entropy','no_new_training_or_inference':True},indent=2))
(out/'manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name!='manifest.json'},indent=2))
print(last.round(6).to_string())

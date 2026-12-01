"""After successful completion, audit full clock and summarize Client contribution."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/workspace/HSFL/src/results/20261121_budget_straggler_mitigation')
METHODS=('B0','B1','B2','MAX','CAP15','CAP10')
def read(p):return json.loads(p.read_text())
def main():
    out=ROOT/'final_review'
    if out.exists():assert read(out/'status.json')['status']=='waiting_for_main_completion'
    else:out.mkdir()
    (out/'status.json').write_text(json.dumps(dict(status='waiting_for_main_completion')))
    while True:
        state=read(ROOT/'status.json')
        if state['status']=='failed':
            (out/'status.json').write_text(json.dumps(dict(status='stopped',reason='main failed; no automatic retry')));return
        if state['status']=='completed':break
        time.sleep(30)
    assert read(ROOT/'completion_review.json')['status']=='passed'
    rows=[];classes=[];artifacts={};budget_matrices={};fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for k in METHODS:
        p=ROOT/'main/seed42'/k
        s=pd.read_csv(p/'system_rounds.csv',float_precision='round_trip');a=pd.read_csv(p/'training_accuracy.csv',float_precision='round_trip')
        c=pd.read_csv(p/'controller_rounds.csv',float_precision='round_trip')
        budget_matrices[k]=c.pivot(index='client_id',columns='round',values='r_i')
        total=s.round_completion_time+s.fedavg_time+s.model_upload_time+s.model_broadcast_time
        assert len(s)==100 and np.allclose(total.cumsum(),a.cumulative_training_fedavg_s,rtol=1e-12,atol=1e-7)
        axes[0].plot(s['round'],total,label=k)
        median=c.groupby('round').client_completion_time.median().reindex(s['round']).to_numpy()
        axes[1].plot(s['round'],s.round_completion_time/median,label=k)
        for lo,hi in ((1,100),(81,100)):
            subset=c[c['round'].between(lo,hi)]
            for cid,g in subset.groupby('client_id'):
                rows.append(dict(method=k,first_round=lo,last_round=hi,client_id=int(cid),network_tier='slow' if cid<3 else 'medium' if cid<7 else 'fast',
                    completion_s=float(g.client_completion_time.mean()),sync_idle_s=float(g.round_end_sync_wait.mean()),sd_GB=float(g.sd_upload_bytes.sum()/1e9),
                    selected_samples=int(g.selected_sd_count.sum()),mean_ratio=float(g.effective_ratio.mean())))
        contribution=pd.read_csv(p/'selected_class_distribution.csv');contribution['method']=k
        contribution=contribution.groupby(['method','client_id','label'])[['full_count','selected_count']].sum().reset_index();classes.append(contribution)
    pd.DataFrame(rows).to_csv(out/'client_summary.csv',index=False)
    pd.concat(classes).to_csv(out/'client_class_contributions.csv',index=False)
    axes[0].set(ylabel='Virtual seconds / total round',title='Primary round time: training + FedAvg + model upload/broadcast')
    axes[1].set(ylabel='Last / median Client completion',xlabel='Round',title='Straggler ratio uses training horizon only')
    for ax in axes:ax.grid(alpha=.2);ax.legend(ncol=3)
    fig.tight_layout()
    for ext in ('png','pdf'):
        p=out/('total_round_time_and_straggler_ratio.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');artifacts[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,7),sharex=True,sharey=True,constrained_layout=True)
    for ax,k in zip(axes.flat,METHODS):
        im=ax.imshow(budget_matrices[k],aspect='auto',origin='lower',vmin=.1,vmax=1.,extent=[.5,100.5,-.5,9.5],cmap='viridis')
        ax.set(title=k,xlabel='Round',ylabel='Client',yticks=range(10))
    fig.colorbar(im,ax=list(axes.flat),label='Applied final budget',fraction=.025,pad=.02)
    for ext in ('png','pdf'):
        p=out/('applied_budget_heatmap_readable.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');artifacts[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    plt.close(fig)
    result=dict(status='passed',primary_time_reintegrated_all600_rounds=True,artifacts=artifacts,E2_executed=False,E3_implemented=False,
        note='Full total round time includes aggregation/model exchange; synchronization idle excludes them. Class contribution is selected training samples, not class Test accuracy.')
    (out/'status.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()

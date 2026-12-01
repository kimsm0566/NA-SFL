"""Audit logical completion/synchronization idle for completed MAX(C,D1)."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC=Path('/workspace/HSFL/src');RUN=SRC/'results/20261120_max_sd_r100/main/seed42/D1'
OUT=SRC/'results/20261121_max_d1_straggler_idle'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    physical=Path('/mnt/data/sunmin/HSFL_results')/OUT.name
    assert not OUT.exists() and not physical.exists()
    physical.mkdir();OUT.symlink_to(physical,target_is_directory=True)
    inputs={str(p):sha(p) for p in (RUN/'controller_rounds.csv',RUN/'system_rounds.csv')}
    c=pd.read_csv(RUN/'controller_rounds.csv',float_precision='round_trip')
    s=pd.read_csv(RUN/'system_rounds.csv',float_precision='round_trip').set_index('round')
    assert len(c)==1000 and len(s)==100
    rows=[];residual=0.
    for rid,own in c.groupby('round'):
        own=own.sort_values('client_id');h=float(s.loc[rid,'round_completion_time']);times=own.client_completion_time
        assert np.allclose(h-times,own.round_end_sync_wait,atol=1e-8,rtol=1e-12)
        parts=own[['client_compute_time','upload_time','download_time','server_processing_time','queue_waiting_time']].sum(axis=1)
        residual=max(residual,float(np.abs(parts-times).max()))
        assert np.allclose(parts,times,atol=1e-7,rtol=1e-12)
        row=dict(round=int(rid),horizon_s=h,fastest_s=float(times.min()),median_s=float(times.median()),mean_completion_s=float(times.mean()),
            gap_s=float(times.max()-times.min()),tail_over_median_s=float(h-times.median()),slowest_over_median=float(h/times.median()),
            mean_sync_idle_s=float(own.round_end_sync_wait.mean()),sync_idle_fraction=float(own.round_end_sync_wait.sum()/(10*h)),
            mean_compute_s=float(own.client_compute_time.mean()),mean_upload_s=float(own.upload_time.mean()),mean_download_s=float(own.download_time.mean()),
            mean_server_service_s=float(own.server_processing_time.mean()),mean_server_queue_s=float(own.queue_waiting_time.mean()),
            slowest_client=int(own.loc[times.idxmax(),'client_id']),over_1p2_median_clients=int((times>1.2*times.median()).sum()))
        rows.append(row)
    rounds=pd.DataFrame(rows);rounds.to_csv(OUT/'by_round.csv',index=False)
    matrix=c.pivot(index='client_id',columns='round',values='round_end_sync_wait')
    def describe(lo,hi):
        x=rounds[rounds['round'].between(lo,hi)];own=c[c['round'].between(lo,hi)]
        h=float(x.horizon_s.sum())
        out=dict(rounds=[lo,hi],mean_horizon_s=float(x.horizon_s.mean()),mean_gap_s=float(x.gap_s.mean()),
            mean_tail_over_median_s=float(x.tail_over_median_s.mean()),mean_slowest_over_median=float(x.slowest_over_median.mean()),
            mean_sync_idle_per_client_per_round_s=float(x.mean_sync_idle_s.mean()),sync_idle_fraction_weighted=float(own.round_end_sync_wait.sum()/(10*h)),
            mean_within_round_sync_idle_fraction=float(x.sync_idle_fraction.mean()),mean_over_1p2_median_clients=float(x.over_1p2_median_clients.mean()),
            mean_server_queue_per_client_round_s=float(own.queue_waiting_time.mean()),mean_server_service_per_client_round_s=float(own.server_processing_time.mean()),
            noncompute_fraction_weighted=float(1-own.client_compute_time.sum()/(10*h)),slowest_client_counts={str(int(k)):int(v) for k,v in x.slowest_client.value_counts().sort_index().items()})
        groups=[]
        for name,ids in [('slow9to11',[0,1,2]),('medium45to55',[3,4,5,6]),('fast90to110',[7,8,9])]:
            g=own[own.client_id.isin(ids)]
            groups.append(dict(group=name,clients=ids,mean_completion_s=float(g.client_completion_time.mean()),mean_sync_idle_s=float(g.round_end_sync_wait.mean())))
        out['network_groups']=groups
        return out
    summary={name:describe(lo,hi) for name,lo,hi in [('all',1,100),('after_warmup',3,100),('last20',81,100),('R1',1,1),('R100',100,100)]}
    byclient=c.groupby('client_id')[['client_completion_time','round_end_sync_wait','client_compute_time','upload_time','download_time','queue_waiting_time','server_processing_time']].mean()
    byclient['slowest_rounds']=rounds.slowest_client.value_counts().reindex(byclient.index,fill_value=0)
    byclient.to_csv(OUT/'by_client.csv')
    c[c['round']==100].to_csv(OUT/'R100_clients.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    artifacts={}
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            p=OUT/(name+'.'+ext);fig.savefig(p,dpi=165,bbox_inches='tight');artifacts[p.name]=sha(p)
        plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    ax=axes[0]
    for col,label,color in [('horizon_s','Last Client / round end','#c55845'),('median_s','Median Client completion','#3875ae'),('fastest_s','First Client completion','#459678')]:
        ax.plot(rounds['round'],rounds[col],label=label,color=color,lw=2)
    ax.fill_between(rounds['round'],rounds.median_s,rounds.horizon_s,color='#c55845',alpha=.12,label='Tail after median completion')
    ax.set(ylabel='Virtual seconds',title='MAX(C,D1), seed42 | Client completion spread');ax.legend(fontsize=9);ax.grid(alpha=.2)
    ax=axes[1];ax.plot(rounds['round'],rounds.mean_sync_idle_s,color='#835db4',lw=2,label='Mean end-of-round synchronization idle / Client')
    ax.set(xlabel='Round',ylabel='Virtual seconds / Client');ax.grid(alpha=.2);ax.legend(loc='upper right')
    ax2=ax.twinx();ax2.plot(rounds['round'],100*rounds.sync_idle_fraction,color='#9a9a36',ls='--',label='Idle share of available Client time')
    ax2.set(ylabel='Synchronization idle (%)',ylim=(0,100));ax2.legend(loc='lower right')
    save(fig,'straggler_and_idle_vs_round')
    fig,ax=plt.subplots(figsize=(12,4.6));im=ax.imshow(matrix,aspect='auto',origin='lower',extent=[.5,100.5,-.5,9.5],cmap='magma')
    ax.set(xlabel='Round',ylabel='Client ID',yticks=range(10),title='End-of-round synchronization idle | communication and Server waits excluded')
    fig.colorbar(im,ax=ax,label='Virtual seconds');save(fig,'client_sync_idle_heatmap')
    last=c[c['round']==100].sort_values('client_id');fig,ax=plt.subplots(figsize=(12,5));bottom=np.zeros(10)
    columns=[('client_compute_time','Client compute incl Aux','#4a79ae'),('upload_time','SD upload','#db9b45'),('server_processing_time','Server service','#9e69a6'),('queue_waiting_time','Server queue','#b74949'),('download_time','Gradient download','#4a9a83'),('round_end_sync_wait','End synchronization idle','#bfc4ca')]
    for col,label,color in columns:
        y=last[col].to_numpy();ax.bar(last.client_id,y,bottom=bottom,label=label,color=color);bottom+=y
    assert np.allclose(bottom,s.loc[100,'round_completion_time'],rtol=1e-12,atol=1e-7)
    ax.set(xlabel='Client ID',ylabel='Virtual seconds',xticks=range(10),title='Round100 Client time composition | aggregation/model exchange excluded');ax.legend(ncol=3,fontsize=8)
    save(fig,'R100_client_time_composition')
    for p,h in inputs.items():assert sha(Path(p))==h
    result=dict(status='passed',summary=summary,R100_round=rounds.iloc[-1].to_dict(),inputs=inputs,artifacts=artifacts,
        max_completion_decomposition_residual_s=residual,definitions=dict(sync_idle='last Client completion minus own completion; excludes aggregation/model transfer',
        noncompute='modeled Client not computing: communication, Server service/queue and end sync wait; not measured GPU utilization',straggler='report completion spread and tail after median; >1.2x median count is descriptive chosen threshold'),
        limitations=['Analytical virtual system clock, not A5000 wall seconds','No matched100R C-off counterfactual; cannot infer causal improvement from C alone'])
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(summary=summary,R100=rounds.iloc[-1].to_dict()),indent=2))
if __name__=='__main__':main()

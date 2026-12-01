"""Controller and seven-ablation plots; absent virtual time stays unmeasured."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def report(folder):
    folder=Path(folder);out=folder/'comparison';out.mkdir(exist_ok=False)
    runs={p.name:p for p in sorted(folder.iterdir()) if p.is_dir() and (p/'training_accuracy.csv').exists()}
    assert all(json.loads((p/'status.json').read_text())['status']=='completed' for p in runs.values())
    curves={k:pd.read_csv(p/'training_accuracy.csv') for k,p in runs.items()}
    controllers={k:pd.read_csv(p/'controller_rounds.csv') for k,p in runs.items()}
    systems={k:pd.read_csv(p/'system_rounds.csv') for k,p in runs.items()}
    decisions={k:pd.read_csv(p/'controller_decisions.csv') for k,p in runs.items()}
    transmission={k:pd.read_csv(p/'sd_transmission_per_round.csv') for k,p in runs.items()}
    rows=[];tta=[]
    for key,a in curves.items():
        t=transmission[key];virtual=bool(a.clock.eq('virtual').all())
        rows.append(dict(run=key,clock=a.clock.iloc[0],rounds=len(a),final_accuracy=float(a.server_test_accuracy.iloc[-1]),best_accuracy=float(a.server_test_accuracy.max()),
            original_visits=int(t.original_samples.sum()),server_samples=int(t.selected_samples.sum()),sd_upload_bytes=int(t.sd_upload_bytes.sum()),gradient_download_bytes=int(t.gradient_download_bytes.sum()),
            model_upload_bytes=int(t.model_upload_bytes.sum()),model_broadcast_bytes=int(t.model_broadcast_bytes.sum()),
            cumulative_primary_time_s=float(a.cumulative_training_fedavg_s.iloc[-1]),simulated_time_measured=virtual,
            actual_training_fedavg_s=float(a.actual_training_wall_s.sum()+a.actual_fedavg_wall_s.sum()),
            initial_global_budget=float(controllers[key].b_global.iloc[0]),last_global_budget=float(controllers[key].b_global.iloc[-1])))
        for target in (30.,40.,45.):
            crossing=a[a.server_test_accuracy>=target]
            tta.append(dict(run=key,threshold_accuracy=target,clock=a.clock.iloc[0],first_crossing_round=int(crossing['round'].iloc[0]) if len(crossing) else None,
                simulated_tta_s=float(crossing.cumulative_training_fedavg_s.iloc[0]) if virtual and len(crossing) else None,
                status='observed' if virtual and len(crossing) else ('not_reached' if virtual else 'unmeasured_virtual_clock_OFF'),
                target_source='prior Full SD seed42/43/44 each attained30/40/45 within20R; fixed before this smoke'))
    pd.DataFrame(rows).to_csv(out/'experiment_summary.csv',index=False);pd.DataFrame(tta).to_csv(out/'tta.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots=out/'plots';plots.mkdir();artifacts={}
    def save(fig,name):
        fig.tight_layout();artifacts[name]={}
        for ext in ('png','pdf'):
            path=plots/f'{name}.{ext}';fig.savefig(path,dpi=150);artifacts[name][ext]=dict(path=str(path.relative_to(out)),sha256=sha(path))
        plt.close(fig)
    def client_panel(column,name,ylabel):
        fig,axes=plt.subplots(2,4,figsize=(17,8),squeeze=False)
        for ax,(key,df) in zip(axes.flat,controllers.items()):
            for cid,g in df.groupby('client_id'):ax.plot(g['round'],g[column],label=f'C{cid}',lw=1)
            ax.set(title=key,xlabel='Round',ylabel=ylabel);ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(controllers):]:ax.axis('off')
        axes.flat[0].legend(fontsize=6,ncol=2);save(fig,name)
    client_panel('r_i','client_sd_ratio_vs_round','Planned ratio')
    client_panel('client_completion_time','client_completion_vs_round','Round-origin completion (s)')
    client_panel('high_entropy_ratio','high_entropy_ratio_vs_round','All-original-visit high H fraction')
    client_panel('queue_free_time','queue_free_completion_vs_round','Completion minus Queue (s)')
    for column,name,ylabel,table in [('b_global','global_budget_vs_round','Applied Global budget',controllers),
        ('completion_gap','completion_gap_vs_round','Max-min Client completion (s)',systems)]:
        fig,ax=plt.subplots(figsize=(9,5))
        for key,df in table.items():ax.plot(df['round'].unique(),df.groupby('round')[column].first(),marker='o',label=key)
        ax.set(xlabel='Round',ylabel=ylabel);ax.legend();ax.grid(alpha=.2);save(fig,name)
    for col,name,ylabel in [('server_test_accuracy','accuracy_vs_round','Global Test accuracy (%)'),('test_loss','test_loss_vs_round','Global Test CE'),('auxiliary_accuracy','auxiliary_accuracy_vs_round','Online full-batch Aux accuracy (%)')]:
        fig,ax=plt.subplots(figsize=(9,5))
        for key,a in curves.items():ax.plot(a['round'],a[col],marker='o',label=key)
        ax.set(xlabel='Round',ylabel=ylabel,title='Short functional smoke; not convergence evidence');ax.legend();ax.grid(alpha=.2);save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for key,a in curves.items():
        axes[0].plot(a.cumulative_training_fedavg_s,a.server_test_accuracy,label=key)
        if a.clock.eq('virtual').all():axes[1].plot(a.cumulative_training_fedavg_s,a.server_test_accuracy,label=key)
    axes[0].set(xlabel='Primary training+FedAvg clock (s)',ylabel='Test accuracy (%)',title='Wall clock is diagnostic when simulation OFF')
    axes[1].set(xlabel='Simulated training+FedAvg+model-transfer s',ylabel='Test accuracy (%)',title='Virtual clock only')
    if not any(a.clock.eq('virtual').all() for a in curves.values()):axes[1].text(.5,.5,'Unmeasured: network/compute simulation OFF',ha='center',transform=axes[1].transAxes,wrap=True)
    axes[0].legend(fontsize=8);save(fig,'accuracy_vs_time')
    fig,ax=plt.subplots(figsize=(10,5));valid=[r for r in tta if r['simulated_tta_s'] is not None]
    if valid:
        for key in runs:
            own=[r for r in valid if r['run']==key];ax.plot([r['threshold_accuracy'] for r in own],[r['simulated_tta_s'] for r in own],marker='o',label=key)
        ax.legend()
    else:ax.text(.5,.5,'Simulated TTA unavailable: virtual clock OFF\nNo TTA improvement claim',ha='center',transform=ax.transAxes)
    ax.set(xlabel='Target Test accuracy (%)',ylabel='Simulated TTA (s)');save(fig,'tta_comparison')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for key,t in transmission.items():
        axes[0].plot(t['round'],t.sd_upload_bytes/1e6,label=key);axes[1].plot(t['round'],t.gradient_download_bytes/1e6,label=key)
    for ax,label in zip(axes,['SD upload','Gradient download']):ax.set(xlabel='Round',ylabel='Tensor payload MB',title=label);ax.grid(alpha=.2)
    axes[0].legend();save(fig,'payload_vs_round')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for key,s in systems.items():
        axes[0].plot(s['round'],s.server_idle_fraction*100,label=key);axes[1].plot(s['round'],s.mean_waiting_jobs,label=key)
    axes[0].set(xlabel='Round',ylabel='Server service idle (%)',title='Not physical GPU idle');axes[1].set(xlabel='Round',ylabel='Mean waiting jobs')
    axes[0].legend();save(fig,'server_idle_queue_vs_round')
    result=dict(status='completed',functional_smoke_only=True,variants=list(runs),artifacts=artifacts,summary=rows,
        tta=tta,convergence_verified=False,tta_improvement_verified=False,time_balancing_efficacy_verified=False,
        controller_raw_ema_clipped_applied='controller_decisions.csv',per_run_standard_four=True,
        limits=['Single seed,3R,2batches/client','Default Phase2.5 network/compute OFF','GPU wall clocks not modeled heterogeneity',
            'Global budget may remain1 when high_entropy_ratio+rho >=1; stress fixture .9 threshold is marked separately',
            'Aux independent pre-step entropy; no accuracy feedback','Queue feedback contains FCFS interference; queue-free is diagnostic'])
    (out/'comparison.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(dict(status='completed',plots=len(artifacts),variants=list(runs))),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);args=p.parse_args();report(args.folder)

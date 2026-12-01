"""Completed-policy diagnostics and three-seed summaries; no model execution."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LABELS={'D0':'Global / fixed 0.5','D1':'Client / fixed 0.5','D2':'Client / dynamic Otsu','D3':'Client / reference Otsu'}
COLORS=dict(zip(LABELS,['#3479b9','#dc8732','#349f7a','#a263b0']))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def report(folder,final=False):
    folder=Path(folder);out=folder/'comparison';out.mkdir(exist_ok=False);plots=out/'plots';plots.mkdir();artifacts={}
    seeds=(42,43,44) if final else (int(folder.name.removeprefix('seed')),)
    roots={(seed,k):(folder/f'seed{seed}'/k if final else folder/k) for seed in seeds for k in LABELS}
    frames={};rows=[];tta=[];entropy={};ctrl={};decisions={};systems={};tx={}
    for (seed,key),root in roots.items():
        status=read(root/'status.json');assert status['status']=='completed'
        a=pd.read_csv(root/'training_accuracy.csv');frames[seed,key]=a
        e=pd.read_csv(root/'entropy_rounds.csv');c=pd.read_csv(root/'controller_rounds.csv');s=pd.read_csv(root/'system_rounds.csv');t=pd.read_csv(root/'sd_transmission_per_round.csv')
        entropy[seed,key]=e;ctrl[seed,key]=c;systems[seed,key]=s;tx[seed,key]=t;decisions[seed,key]=pd.read_csv(root/'controller_decisions.csv')
        horizon=s.round_completion_time.sum()
        rows.append(dict(seed=seed,policy=key,rounds=len(a),final_accuracy=float(a.server_test_accuracy.iloc[-1]),best_accuracy=float(a.server_test_accuracy.max()),
            best_round=int(a.loc[a.server_test_accuracy.idxmax(),'round']),last5_accuracy=float(a.server_test_accuracy.tail(5).mean()),last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),
            final_loss=float(a.test_loss.iloc[-1]),auxiliary_accuracy=float(a.auxiliary_accuracy.iloc[-1]),server_samples=int(t.selected_samples.sum()),
            total_sd_GB=float(t.sd_upload_bytes.sum()/1e9),gradient_GB=float(t.gradient_download_bytes.sum()/1e9),model_ul_GB=float(t.model_upload_bytes.sum()/1e9),model_dl_GB=float(t.model_broadcast_bytes.sum()/1e9),
            sd_reduction_percent=float(100*(1-t.selected_samples.sum()/t.original_samples.sum())),virtual_s=float(a.cumulative_training_fedavg_s.iloc[-1]),
            actual_training_fedavg_s=float(a.actual_training_wall_s.sum()+a.actual_fedavg_wall_s.sum()),
            mean_waiting_jobs=float((s.mean_waiting_jobs*s.round_completion_time).sum()/horizon),queue_nonempty_percent=float((s.queue_nonempty_fraction*s.round_completion_time).sum()/horizon*100),
            server_idle_percent=float(s.server_idle_s.sum()/horizon*100),completion_gap_last=float(s.completion_gap.iloc[-1]),
            fallback_observations=int(e.threshold_fallback_used.sum()),diagnostic_otsu_fallbacks=int(e.fallback.sum()),weak_or_unimodal_observations=int(e.weak_or_unimodal.sum())))
        for target in (30,40,45):
            cross=a[a.server_test_accuracy>=target]
            tta.append(dict(seed=seed,policy=key,target=target,reached=bool(len(cross)),round=int(cross['round'].iloc[0]) if len(cross) else None,
                virtual_s=float(cross.cumulative_training_fedavg_s.iloc[0]) if len(cross) else None))
    summary=pd.DataFrame(rows);summary.to_csv(out/'summary_by_seed.csv',index=False);td=pd.DataFrame(tta);td.to_csv(out/'tta_by_seed.csv',index=False)
    numeric=[c for c in summary.select_dtypes('number').columns if c not in ('seed','rounds','best_round')]
    agg=summary.groupby('policy')[numeric].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns];agg.to_csv(out/'summary_mean_std.csv')
    grouped_tta=td.groupby(['policy','target']).agg(reached_seeds=('reached','sum'),conditional_mean_s=('virtual_s','mean'),conditional_std_s=('virtual_s','std'));grouped_tta['total_seeds']=len(seeds);grouped_tta.to_csv(out/'tta_mean_std.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
    def save(fig,name):
        fig.tight_layout();artifacts[name]={}
        for ext in ('png','pdf'):
            p=plots/f'{name}.{ext}';fig.savefig(p,dpi=160,bbox_inches='tight');artifacts[name][ext]=dict(path=str(p.relative_to(out)),sha256=sha(p))
        plt.close(fig)
    def line_plot(name,column,ylabel,collection=frames,xcol='round'):
        fig,ax=plt.subplots(figsize=(9,5))
        for k in LABELS:
            own=[collection[seed,k] for seed in seeds];arr=np.stack([a[column].to_numpy(float) for a in own]);x=np.stack([a[xcol].to_numpy(float) for a in own]).mean(0);mean=arr.mean(0)
            ax.plot(x,mean,label=k+' '+LABELS[k],color=COLORS[k],lw=2,marker='o',ms=3)
            if len(seeds)>1:
                sd=arr.std(0,ddof=1);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[k],alpha=.12)
        ax.set(xlabel='Round' if xcol=='round' else 'Mean cumulative virtual training+FedAvg+model transfer seconds',ylabel=ylabel,
            title=('3 seeds: mean +/- sample SD' if final else f'Seed {seeds[0]}')+('; time coordinates aligned by round' if xcol!='round' else ''))
        ax.grid(alpha=.2);ax.legend(fontsize=8);save(fig,name)
    line_plot('accuracy_vs_round','server_test_accuracy','Global Test accuracy (%)')
    line_plot('accuracy_vs_time','server_test_accuracy','Global Test accuracy (%)',xcol='cumulative_training_fedavg_s')
    line_plot('test_loss_vs_round','test_loss','Global Test CE')
    line_plot('auxiliary_accuracy_vs_round','auxiliary_accuracy','All-original-visit Aux accuracy (%)')
    line_plot('sd_upload_vs_round','sd_upload_bytes','SD upload bytes (all10Clients)',tx)
    line_plot('completion_gap_vs_round','completion_gap','Client completion gap (virtual s)',systems)
    line_plot('server_queue_vs_round','mean_waiting_jobs','Time-weighted waiting Jobs within round',systems)
    for seed in seeds:
        for collection,column,name,label in [(ctrl,'effective_ratio','client_sd_ratio','Actual selected fraction'),(entropy,'entropy_mean','mean_entropy','Mean normalized entropy'),
            (entropy,'entropy_median','median_entropy','Median normalized entropy'),(entropy,'threshold','entropy_threshold','Applied observation threshold'),
            (entropy,'high_entropy_ratio','high_entropy_ratio','All-original high H fraction'),(ctrl,'applied_budget','client_budget','Applied Client budget'),
            (decisions,'b_raw','raw_budget','Raw next budget'),(decisions,'b_ema','ema_budget','EMA next budget')]:
            fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
            for ax,k in zip(axes.flat,LABELS):
                f=collection[seed,k];rc='observed_round' if 'observed_round' in f else 'round'
                for cid,g in f.groupby('client_id'):ax.plot(g[rc],g[column],label=f'C{cid}',lw=1)
                ax.set(title=k+' '+LABELS[k],xlabel='Observed round' if rc=='observed_round' else 'Round',ylabel=label);ax.grid(alpha=.2)
            axes.flat[0].legend(ncol=5,fontsize=7);fig.suptitle(f'Seed{seed}: {label}',fontweight='bold');save(fig,f'{name}_seed{seed}')
        hist_rounds=[r for r in (1,5,10,20) if (roots[seed,'D2']/'entropy'/f'round{r:02d}.json').exists()]
        fig,axes=plt.subplots(3,len(hist_rounds),figsize=(4*len(hist_rounds),9),squeeze=False)
        centers=(np.arange(256)+.5)/256
        for i,cid in enumerate((0,3,7)):
            for j,rid in enumerate(hist_rounds):
                ax=axes[i,j]
                for k in ('D2','D3'):
                    item=read(roots[seed,k]/'entropy'/f'round{rid:02d}.json')['clients'][cid]
                    hist=np.array(item['histogram'],dtype=float);hist/=hist.sum()
                    ax.step(centers,hist,where='mid',color=COLORS[k],lw=1,label=k+' entropy distribution')
                    ax.axvline(item['threshold'],color=COLORS[k],ls='--',lw=1.5,label=k+' used threshold')
                ax.set(title=f'C{cid} ({"slow" if cid==0 else "medium" if cid==3 else "fast"}), R{rid}',xlim=(0,1),xlabel='Normalized entropy',ylabel='Fraction / fixed bin');ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=7);fig.suptitle(f'Seed{seed}: D2 dynamic vs D3 reference; each policy has its own learned distribution',fontweight='bold');save(fig,f'entropy_histograms_seed{seed}')
    fig,ax=plt.subplots(figsize=(10,5));positions=np.arange(4);width=.24
    for offset,(metric,label) in enumerate([('final_accuracy','Final'),('best_accuracy','Best'),('last10_accuracy','Last10')]):
        values=[summary[summary.policy==k][metric].mean() for k in LABELS];errors=[summary[summary.policy==k][metric].std(ddof=1) if len(seeds)>1 else 0 for k in LABELS]
        ax.bar(positions+(offset-1)*width,values,width,label=label,yerr=errors,capsize=3)
    ax.set(xticks=positions,xticklabels=list(LABELS),ylabel='Accuracy (%)',title='Mean +/- sample SD' if final else f'Seed{seeds[0]}');ax.legend();save(fig,'accuracy_summary')
    fig,ax=plt.subplots(figsize=(9,5))
    for k in LABELS:
        own=[summary[(summary.policy==k)&(summary.seed==seed)].iloc[0] for seed in seeds]
        ax.scatter([r.total_sd_GB for r in own],[r.last10_accuracy for r in own],color=COLORS[k],alpha=.6)
        ax.scatter(np.mean([r.total_sd_GB for r in own]),np.mean([r.last10_accuracy for r in own]),color=COLORS[k],s=110,marker='X',label=k+' '+LABELS[k])
    ax.set(xlabel='Cumulative SD upload (decimal GB)',ylabel='Last10 mean accuracy (%)');ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,'payload_accuracy_tradeoff')
    fig,ax=plt.subplots(figsize=(10,5))
    for k in LABELS:
        group=grouped_tta.loc[k];ax.plot(group.index,group.conditional_mean_s,marker='o',color=COLORS[k],label=k+' conditional on reaching')
        for target,row in group.iterrows():
            if np.isfinite(row.conditional_mean_s):ax.annotate(f'{int(row.reached_seeds)}/{len(seeds)}',(target,row.conditional_mean_s),fontsize=8)
    ax.set(xlabel='Target accuracy (%)',ylabel='First-crossing virtual seconds',title='Unreached targets stay missing; labels = reached / total seeds');ax.legend(fontsize=8);save(fig,'tta_comparison')
    # Aggregate answer metrics stay descriptive; no automatic winner/extra experiments.
    output=dict(status='completed',seeds=list(seeds),policies=list(LABELS),artifacts=artifacts,summary=rows,tta=tta,
        std_ddof=1,full_rounds=20,clock='virtual training+FedAvg+model transfers; Test excluded',
        limits=['20R initial validation, not long-run convergence','3seed uncertainty' if final else 'single seed interim report',
            'Otsu split is not evidence of two real difficulty populations','Low Aux entropy can include confident wrong predictions',
            'No C time balancing; no optimal completion alignment claim','Controller CPU/Otsu overhead not assigned virtual costs; original system accounting unchanged',
            'Same frozen network trace across policies and seeds; data/model RNG uses respective seed',
            'Time graph means are aligned by round, not pointwise equal-time averaging','TTA means conditional on reaching; inspect reached counts'])
    (out/'comparison.json').write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(dict(status='completed',plots=len(artifacts),seeds=list(seeds))))
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--final',action='store_true');args=p.parse_args();report(args.folder,args.final)

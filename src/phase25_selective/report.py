"""Three-seed comparison, class-bias analysis and a provisional Phase3 policy."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

MODES=('full','random','entropy','mix80','mix50')
LABELS=dict(full='Full SD',random='Random 20%',entropy='Entropy 20%',mix80='Entropy80 + Random20',mix50='Entropy50 + Random50')
COLORS=dict(full='#3b6fb6',random='#777777',entropy='#df941f',mix80='#2b9d74',mix50='#9967b5')
FRACTIONS=dict(random=0.,entropy=1.,mix80=.8,mix50=.5)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def dump(p,v):Path(p).write_text(json.dumps(clean(v),indent=2,sort_keys=True,allow_nan=False)+'\n')

def choose(root):
    root=Path(root);rows=[]
    for mode in ('mix80','mix50'):
        folder=root/'main/seed42'/mode
        assert read(folder/'status.json')['status']=='completed'
        a=pd.read_csv(folder/'training_accuracy.csv');s=pd.read_csv(folder/'sampling_metrics.csv')
        rows.append(dict(mode=mode,last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),final_accuracy=float(a.server_test_accuracy.iloc[-1]),
            tv_distance=float(s[s['round']>=2].selection_class_total_variation.mean())))
    ranked=sorted(rows,key=lambda r:(-r['last10_accuracy'],-r['final_accuracy'],r['tv_distance'],r['mode']!='mix80'))
    result=dict(status='selected',winner=ranked[0]['mode'],criterion='last10, then final, then lower TV, then mix80',seed=42,candidates=rows,
        limitation='Step1 winner selection on seed42 is selection optimism; independent seeds43/44 reported separately')
    path=root/'step1_selection.json'
    if path.exists():raise RuntimeError('Selection must be pre-recorded once')
    dump(path,result);return result

def report(root):
    root=Path(root);out=root/'comparison';out.mkdir(exist_ok=False)
    winner=read(root/'step1_selection.json')['winner'];core=('full','random','entropy',winner)
    curves={};rows=[];bias=[];trans=[];class_rows=[];global_rows=[];orders=[];raw_hashes={};class_figures=0
    for seed in (42,43,44):
        group=root/'main'/f'seed{seed}';proof=read(group/'audit.json');assert proof['status']=='passed'
        modes=MODES if seed==42 else core
        for mode in modes:
            folder=group/mode;a=pd.read_csv(folder/'training_accuracy.csv');s=pd.read_csv(folder/'sampling_metrics.csv');s=s[s['round']>=2]
            c=pd.read_csv(folder/'selected_class_distribution.csv');c=c[c['round']>=2]
            t=pd.read_csv(folder/'sd_transmission_per_round.csv');curves[seed,mode]=a
            assert len(a)==20 and set(a.seed)=={seed}
            rows.append(dict(seed=seed,mode=mode,label=LABELS[mode],reused_from_phase2=(seed==42 and mode in ('full','random','entropy')),
                final_accuracy=float(a.server_test_accuracy.iloc[-1]),best_accuracy=float(a.server_test_accuracy.max()),
                best_round=int(a.loc[a.server_test_accuracy.idxmax(),'round']),last5_accuracy=float(a.server_test_accuracy.tail(5).mean()),
                last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),final_test_loss=float(a.test_loss.iloc[-1]),
                final_auxiliary_accuracy=float(a.auxiliary_accuracy.iloc[-1]),tv_distance=float(s.selection_class_total_variation.mean())))
            totals={}
            for label,mask in [('minority',c.local_train_class_fraction.lt(.05)&c.local_train_class_fraction.gt(0)),
                ('middle',c.local_train_class_fraction.ge(.05)&c.local_train_class_fraction.lt(.2)),('majority',c.local_train_class_fraction.ge(.2))]:
                g=c[mask];n=int(g.full_count.sum());m=int(g.selected_count.sum())
                totals[label+'_original_visits']=n;totals[label+'_selected_visits']=m;totals[label+'_selection_rate']=m/n if n else None
            present=c[c.full_count>0];perpair=present.groupby(['client_id','label'])[['full_count','selected_count']].sum()
            for (cid,label),r in perpair.iterrows():
                own=present[(present.client_id==cid)&(present.label==label)]
                class_rows.append(dict(seed=seed,mode=mode,client_id=cid,label=label,original_visits=int(r.full_count),selected_visits=int(r.selected_count),
                    selection_rate=float(r.selected_count/r.full_count),local_train_fraction=float(own.local_train_class_fraction.iloc[0]),
                    rounds_selected=int(own.selected_count.gt(0).sum()),rounds_present=len(own)))
            for label,g in c.groupby('label'):
                global_rows.append(dict(seed=seed,mode=mode,label=int(label),original_visits=int(g.full_count.sum()),selected_visits=int(g.selected_count.sum()),
                    original_share=float(g.full_count.sum()/c.full_count.sum()),selected_share=float(g.selected_count.sum()/c.selected_count.sum())))
            bias.append(dict(seed=seed,mode=mode,tv_distance=float(s.selection_class_total_variation.mean()),**totals,
                client_class_round_coverage=float(present.selected_count.gt(0).mean()),client_class_ever_coverage=float(perpair.selected_count.gt(0).mean()),
                observed_client_class_pairs=len(perpair),never_selected_pairs=int(perpair.selected_count.eq(0).sum()),
                mean_batch_class_coverage=float(s.mean_batch_class_coverage.mean()),selected_ce=float(s.selected_ce.mean()),unselected_ce=float(s.unselected_ce.mean()),
                selected_entropy=float(s.selected_entropy.mean()),unselected_entropy=float(s.unselected_entropy.mean())))
            trans.append(dict(seed=seed,mode=mode,original_visits=int(t.original_samples.sum()),server_samples=int(t.selected_samples.sum()),
                sd_upload_bytes=int(t.sd_upload_bytes.sum()),gradient_download_bytes=int(t.gradient_download_bytes.sum()),
                model_upload_bytes=int(t.model_upload_bytes.sum()),model_broadcast_bytes=int(t.model_broadcast_bytes.sum()),
                server_steps=int(t.server_jobs.sum()),client_steps=int(t.client_steps.sum()),
                actual_training_fedavg_s=float(a.cumulative_training_fedavg_s.iloc[-1]),actual_eval_s=float(a.actual_test_wall_s.sum()),
                payload_reduction_vs_full=float(1-t.selected_samples.sum()/t.original_samples.sum())))
            order=proof['conditions'][mode]
            orders.append(dict(seed=seed,mode=mode,service_order_sha256=order['full_service_order_sha256'],
                warmup_order_sha256=hashlib.sha256(json.dumps(order['warmup_service_order']).encode()).hexdigest(),
                warmup_test_accuracy=float(a.server_test_accuracy.iloc[0])))
            for path in sorted(folder.rglob('*')):
                if path.is_file() and (path.suffix in ('.csv','.npz') or path.name in ('jobs.json','server_inputs.json','server_batches.json','initial_evaluation.json','initial_model_hashes.json','config.json','partition.json','four_plot_manifest.json','summary.json')):
                    raw_hashes[str(path.relative_to(root))]=sha(path)
            for kinds in read(folder/'standard_plots/four_plot_manifest.json')['artifacts'].values():
                for item in kinds.values():assert sha(folder/item['path'])==item['sha256'];class_figures+=1
    accuracy=pd.DataFrame(rows);b=pd.DataFrame(bias);transmission=pd.DataFrame(trans)
    accuracy.to_csv(out/'seed_accuracy_summary.csv',index=False);b.to_csv(out/'selection_bias_summary.csv',index=False)
    transmission.to_csv(out/'sd_transmission_summary.csv',index=False)
    pd.DataFrame(class_rows).to_csv(out/'client_class_selection_rates.csv',index=False)
    pd.DataFrame(global_rows).to_csv(out/'global_class_distribution.csv',index=False)
    pd.DataFrame(orders).to_csv(out/'fcfs_service_orders.csv',index=False)
    aggregates=[]
    for mode,g in accuracy.groupby('mode',sort=False):
        own=b[b['mode']==mode];entry=dict(mode=mode,label=LABELS[mode],n_seeds=len(g),seeds=','.join(map(str,g.seed)))
        for col in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy','tv_distance'):
            entry[col+'_mean']=float(g[col].mean());entry[col+'_std']=float(g[col].std(ddof=1))
        for col in ('minority_selection_rate','majority_selection_rate','client_class_round_coverage'):
            entry[col+'_mean']=float(own[col].mean());entry[col+'_std']=float(own[col].std(ddof=1))
        aggregates.append(entry)
    agg=pd.DataFrame(aggregates);agg.to_csv(out/'policy_accuracy_summary.csv',index=False)
    deltas=[]
    for seed in (42,43,44):
        own=accuracy[accuracy.seed==seed].set_index('mode')
        for lhs,rhs in [('entropy','random'),(winner,'entropy'),(winner,'random')]:
            deltas.append(dict(seed=seed,lhs=lhs,rhs=rhs,final_delta_pp=float(own.loc[lhs,'final_accuracy']-own.loc[rhs,'final_accuracy']),
                last10_delta_pp=float(own.loc[lhs,'last10_accuracy']-own.loc[rhs,'last10_accuracy']),tv_delta=float(own.loc[lhs,'tv_distance']-own.loc[rhs,'tv_distance'])))
    paired=pd.DataFrame(deltas);paired.to_csv(out/'paired_seed_differences.csv',index=False)
    partial=agg[agg['mode'].isin(('random','entropy',winner))].sort_values(['last10_accuracy_mean','final_accuracy_mean','tv_distance_mean'],ascending=[False,False,True])
    recommendation=str(partial.iloc[0]['mode']);effects={}
    for (lhs,rhs),g in paired.groupby(['lhs','rhs']):
        effects[lhs+'_minus_'+rhs]=dict(last10_mean_delta_pp=float(g.last10_delta_pp.mean()),last10_std_delta_pp=float(g.last10_delta_pp.std(ddof=1)),
            final_mean_delta_pp=float(g.final_delta_pp.mean()),last10_positive_seeds=int(g.last10_delta_pp.gt(0).sum()),
            final_positive_seeds=int(g.final_delta_pp.gt(0).sum()),independent_seed43_44_last10_mean_delta_pp=float(g[g.seed!=42].last10_delta_pp.mean()))
    correlations={}
    for seed in (42,43,44):
        g=accuracy[(accuracy.seed==seed)&(accuracy['mode']!='full')]
        correlations[str(seed)]=dict(n_policies=len(g),tv_last10_pearson=float(g.tv_distance.corr(g.last10_accuracy)),tv_last10_spearman=float(g.tv_distance.corr(g.last10_accuracy,method='spearman')))
    plots=out/'plots';plots.mkdir();artifacts={}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.tight_layout();artifacts[name]={}
        for ext in ('png','pdf'):
            path=plots/f'{name}.{ext}';fig.savefig(path,dpi=170);artifacts[name][ext]=dict(path=str(path.relative_to(out)),sha256=sha(path))
        plt.close(fig)
    for column,name,ylabel in [('server_test_accuracy','accuracy_vs_round','Global Test accuracy (%)'),('auxiliary_accuracy','auxiliary_accuracy_vs_round','Full-batch online Aux accuracy (%)'),('test_loss','test_loss_vs_round','Global Test mean CE')]:
        fig,axes=plt.subplots(1,3,figsize=(16,4.5),sharey=True)
        for ax,seed in zip(axes,(42,43,44)):
            for mode in MODES:
                if (seed,mode) not in curves:continue
                a=curves[seed,mode];ax.plot(a['round'],a[column],color=COLORS[mode],label=LABELS[mode],lw=1.5)
            ax.set(title=f'Seed {seed}',xlabel='Round',ylabel=ylabel);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);save(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
    for ax,col in zip(axes,('final_accuracy','best_accuracy','last10_accuracy')):
        x=np.arange(len(agg));ax.bar(x,agg[col+'_mean'],yerr=agg[col+'_std'].fillna(0),color=[COLORS[m] for m in agg['mode']],capsize=4)
        ax.set(xticks=x,xticklabels=[m+'\nn='+str(n) for m,n in zip(agg['mode'],agg.n_seeds)],title=col,ylabel='Test accuracy (%)')
        ax.tick_params(axis='x',labelsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Mean ± sample SD; n=1 policy is seed42 only');save(fig,'policy_accuracy_summary')
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(len(agg))
    ax.bar(x,agg.tv_distance_mean,yerr=agg.tv_distance_std.fillna(0),color=[COLORS[m] for m in agg['mode']],capsize=4)
    ax.set(xticks=x,xticklabels=[m+' (n='+str(n)+')' for m,n in zip(agg['mode'],agg.n_seeds)],ylabel='Mean ClientRound TV, R2–20',title='Distribution shift; mean ± sample SD');ax.grid(axis='y',alpha=.2);save(fig,'policy_tv_distance')
    fig,ax=plt.subplots(figsize=(10,4.5))
    for offset,col,label in [(-.18,'minority','Minority <5%'),(.18,'majority','Majority ≥20%')]:
        ax.bar(x+offset,agg[col+'_selection_rate_mean']*100,width=.36,yerr=agg[col+'_selection_rate_std'].fillna(0)*100,capsize=4,label=label)
    ax.set(xticks=x,xticklabels=[m+' (n='+str(n)+')' for m,n in zip(agg['mode'],agg.n_seeds)],ylabel='Selected / original visits (%)',title='R2–20 retention by local class prevalence');ax.legend();save(fig,'minority_majority_selection_rate')
    for metric,name,ylabel in [('last10_accuracy','entropy_mixing_ratio_vs_accuracy','Last10 Global Test accuracy (%)'),('tv_distance','entropy_mixing_ratio_vs_tv','Mean ClientRound TV, R2–20')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for seed,style in [(42,'o-'),(43,'s--'),(44,'^--')]:
            g=accuracy[(accuracy.seed==seed)&(accuracy['mode']!='full')].copy();g['fraction']=g['mode'].map(FRACTIONS);g=g.sort_values('fraction')
            ax.plot(g.fraction*100,g[metric],style,label=f'Seed {seed}')
        ax.set(xlabel='Entropy fraction inside the fixed partial budget (%)',ylabel=ylabel,title='Only seed42 evaluates both mixing candidates',xticks=[0,50,80,100]);ax.grid(alpha=.2);ax.legend();save(fig,name)
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),sharey=True)
    for ax,seed in zip(axes,(42,43,44)):
        for mode in MODES:
            if (seed,mode) not in curves:continue
            a=curves[seed,mode];ax.plot(a.cumulative_training_fedavg_s,a.server_test_accuracy,color=COLORS[mode],label=LABELS[mode])
        ax.set(title=f'Seed {seed} | actual reference',xlabel='Actual training+FedAvg s',ylabel='Test accuracy (%)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=7);fig.suptitle('Shared GPU reference only; network OFF, no TTA claim');save(fig,'accuracy_vs_actual_time_reference')
    total_figures=sum(len(v) for v in artifacts.values())+class_figures
    dump(out/'raw_results_sha256.json',raw_hashes)
    result=dict(status='completed',step1_winner=winner,phase3_default_policy=recommendation,
        decision_rule='Highest three-seed last10 mean among equal-budget policies; provisional given n=3/20R/live FCFS',
        policy_summary=agg.to_dict('records'),seed_summary=accuracy.to_dict('records'),paired_effects=effects,
        exploratory_tv_accuracy_correlations=correlations,causal_selection_bias_claim=False,statistical_significance_claim=False,
        warmup='Full SD R1 all policies; actual FCFS order and accuracy differ',std_ddof=1,network_simulation=False,tta_evaluated=False,
        seed42_reuse='Original Phase2 A/B/C; unchanged raw files; E/F are new independent FCFS runs',
        limitations=['Three seeds only and20R','Changing seed changes partition, model, data order and RNG together',
            'FCFS wall scheduling varies even in full warmup','Winner selected on seed42; separate seed43/44 effect included',
            'Full and partial Server BN batch sizes differ','LocalCE is historical context only and not in new training',
            'Bias correlations are descriptive; no causal proof','Payload bytes exclude labels, indices and protocol headers'],
        main_experiments=13,new_training_runs=10,reused_training_runs=3,main_figure_files=total_figures,raw_files_hashed=len(raw_hashes),artifacts=artifacts)
    dump(out/'comparison.json',result)
    print(json.dumps(clean(dict(status='completed',winner=winner,phase3_default=recommendation,policy_summary=agg.to_dict('records'),figure_files=total_figures))),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--choose',action='store_true');a=p.parse_args()
    print(json.dumps(choose(a.root))) if a.choose else report(a.root)

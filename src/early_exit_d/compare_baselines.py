"""Compare completed A2 and adaptive GPU1 baselines, with metric scope explicit."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    src=Path('/workspace/HSFL/src')
    name='20261125_a2_adaptive_baselines_comparison'
    physical=Path('/mnt/data/sunmin/HSFL_results')/name
    out=src/'results'/name
    assert not physical.exists() and not out.exists()
    physical.mkdir();out.symlink_to(physical,target_is_directory=True)
    a2=src/'results/20261124_early_exit_new_d_attempt02/main/seed42/A2'
    gpu=src/'results/20261121_paper_adaptive_baselines_gpu1/main'
    inputs=[a2/'training_accuracy.csv',a2/'sd_transmission_per_round.csv']
    a=pd.read_csv(inputs[0],float_precision='round_trip')
    tx=pd.read_csv(inputs[1],float_precision='round_trip')
    frames={'A2':pd.DataFrame(dict(round=a['round'],system_accuracy=a.early_exit_accuracy,
        full_model_accuracy=a.server_test_accuracy,virtual_s=a.cumulative_training_fedavg_s,
        visits=a.original_samples,sd_bytes=tx.sd_upload_bytes,
        total_bytes=tx.sd_upload_bytes+tx.gradient_download_bytes+tx.selected_samples*8+
                    tx.model_upload_bytes+tx.model_broadcast_bytes))}
    for method in ['HSFL','MergeSFL']:
        p=gpu/method/'rounds.json';inputs.append(p)
        rows=json.loads(p.read_text())
        frames[method]=pd.DataFrame([dict(round=r['round'],system_accuracy=r['test_accuracy'],
            full_model_accuracy=r['test_accuracy'],virtual_s=r['virtual_training_fedavg_cumulative_s'],
            visits=r['actual_samples'],sd_bytes=r['gradient_bytes'],
            total_bytes=r['sd_payload_bytes']+r['gradient_bytes']+r['model_upload_bytes']+r['model_broadcast_bytes']) for r in rows])
    summaries=[];tta=[]
    for method,df in frames.items():
        assert df['round'].tolist()==list(range(1,len(df)+1)) and df.virtual_s.is_monotonic_increasing
        df.to_csv(out/f'{method}_rounds.csv',index=False)
        for scope,d in [('first100',df.iloc[:100]),('full',df)]:
            summaries.append(dict(method=method,scope=scope,rounds=len(d),
                system_metric='Early-Exit' if method=='A2' else 'full-model',
                final_system_accuracy=d.system_accuracy.iloc[-1],last10_system_accuracy=d.system_accuracy.tail(10).mean(),
                final_full_model_accuracy=d.full_model_accuracy.iloc[-1],last10_full_model_accuracy=d.full_model_accuracy.tail(10).mean(),
                virtual_s=d.virtual_s.iloc[-1],visits=int(d.visits.sum()),
                sd_GB=d.sd_bytes.sum()/1e9,total_GB=d.total_bytes.sum()/1e9))
        for metric in ['system_accuracy','full_model_accuracy']:
            for target in [60,70,75,80]:
                for stable in [1,3]:
                    hits=[i for i in range(len(df)-stable+1) if (df[metric].iloc[i:i+stable]>=target).all()]
                    i=hits[0] if hits else None
                    tta.append(dict(method=method,metric=metric,target=target,consecutive=stable,
                        round=i+1 if i is not None else None,
                        virtual_s=float(df.virtual_s.iloc[i]) if i is not None else None))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(tta).to_csv(out/'tta.csv',index=False)
    colors={'A2':'#d55e00','HSFL':'#0072b2','MergeSFL':'#009e73'}
    for axis in ['round','virtual_s']:
        fig,axs=plt.subplots(1,2,figsize=(13.4,4.8))
        for ax,metric,title in zip(axs,['system_accuracy','full_model_accuracy'],
            ['System predictions: A2 uses client-specific early exit','Full-model predictions: A2 uses Server for all samples']):
            for method,df in frames.items():
                label=method+(' (Early-Exit)' if method=='A2' and metric=='system_accuracy' else
                    ' (Full-Server)' if method=='A2' else ' (full-model)')
                ax.plot(df[axis],df[metric],label=label,color=colors[method],lw=1.5)
                ax.scatter([df[axis].iloc[-1]],[df[metric].iloc[-1]],color=colors[method],s=22)
            ax.set(title=title,xlabel='Round' if axis=='round' else 'Virtual training + aggregation (s)',ylabel='Test accuracy (%)',ylim=(0,90))
            ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9)
        fig.suptitle('A2 (100R) vs adaptive HSFL / MergeSFL (200R) | seed42 | metric scope differs on left',fontsize=11)
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/f'accuracy_vs_{axis}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    for p in inputs:
        assert p.is_file()
    report=dict(status='passed',source_sha256={str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        summaries=summaries,
        caveats=['Left panel compares deployed predictors, not a common prediction architecture: A2 has client-specific Aux and Test ownership; baselines have no matching Aux.',
            'Right panel compares full-model predictions over the official Test set; optimizers and adaptive training paths still differ.',
            'HSFL all-full-local; MergeSFL IDs0-8 only and smaller sample visits; rounds are not matched sample budget.',
            'A2 GPU0, baselines GPU1; virtual time only, not physical speed comparison; controller CPU wall excluded.',
            'Baselines run200R; A2 run100R. First100 table is distinct from full endpoint table.',
            'Single seed, paper-adapted baselines with supplemented unpublished settings; no exact author reproduction claim.'])
    report['artifacts_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out/'review.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(tta).query("metric=='system_accuracy' and target>=70 and consecutive==1").to_string(index=False))


if __name__=='__main__':main()

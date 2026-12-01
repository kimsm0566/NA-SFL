from pathlib import Path
import json
import hashlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def report(root):
    out=root/'comparison';out.mkdir(exist_ok=True)
    frames={m:pd.read_csv(root/'seed42'/m/'training_accuracy.csv') for m in ['A0','A1','A2']}
    summaries=[];tta=[]
    for m,a in frames.items():
        tx=pd.read_csv(root/'seed42'/m/'sd_transmission_per_round.csv')
        system=pd.read_csv(root/'seed42'/m/'system_rounds.csv')
        cr=pd.read_csv(root/'seed42'/m/'controller_rounds.csv')
        last=cr[cr['round']>max(2,len(a)-20)]
        summaries.append(dict(method=m,rounds=len(a),final_early_exit=a.early_exit_accuracy.iloc[-1],
            best_early_exit=a.early_exit_accuracy.max(),last10_early_exit=a.early_exit_accuracy.tail(10).mean(),
            final_full_server=a.server_test_accuracy.iloc[-1],last10_full_server=a.server_test_accuracy.tail(10).mean(),
            final_local_only=a.local_only_accuracy.iloc[-1],offload_last10=a.server_offloading_ratio.tail(10).mean(),
            virtual_s=a.cumulative_training_fedavg_s.iloc[-1],sd_GB=tx.sd_upload_bytes.sum()/1e9,
            last20_slow_effective_ratio=last[last.client_id<3].effective_ratio.mean(),
            last20_mean_sync_idle=system.mean_synchronization_idle_s.tail(20).mean(),
            last20_completion_gap=system.completion_gap.tail(20).mean()))
        for metric in ['early_exit_accuracy','server_test_accuracy']:
            for target in [50,60,65,70]:
                for stable in [1,3]:
                    hits=[i for i in range(len(a)-stable+1) if (a[metric].iloc[i:i+stable]>=target).all()]
                    i=hits[0] if hits else None
                    tta.append(dict(method=m,metric=metric,target=target,consecutive=stable,
                        round=int(a.iloc[i]['round']) if i is not None else None,
                        virtual_s=float(a.iloc[i].cumulative_training_fedavg_s) if i is not None else None,
                        confirmation_round=int(a.iloc[i+stable-1]['round']) if i is not None else None))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(tta).to_csv(out/'tta.csv',index=False)
    for metric,label in [('early_exit_accuracy','Early-Exit accuracy (%)'),('server_test_accuracy','Full-Server accuracy (%)'),
                         ('server_offloading_ratio','Test server offloading ratio'),('local_only_accuracy','Local-only accuracy (%)')]:
        for axis in ['round','cumulative_training_fedavg_s']:
            fig,ax=plt.subplots(figsize=(8,4.7))
            for m,a in frames.items():ax.plot(a[axis],a[metric],label=m)
            ax.set(xlabel='Round' if axis=='round' else 'Virtual training + aggregation (s)',ylabel=label)
            ax.grid(alpha=.2);ax.legend();fig.tight_layout()
            for ext in ['png','pdf']:fig.savefig(out/f'{metric}_vs_{axis}.{ext}',dpi=170)
            plt.close(fig)
    for column in ['actual_sd_ratio','sd_upload_bytes']:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for m in frames:
            x=pd.read_csv(root/'seed42'/m/'sd_transmission_per_round.csv')
            ax.plot(x['round'],x[column]/(1e9 if column.endswith('bytes') else 1),label=m)
        ax.set(xlabel='Round',ylabel='SD upload (GB)' if column.endswith('bytes') else 'Actual SD transmission ratio')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(out/f'{column}.{ext}',dpi=170)
        plt.close(fig)
    (out/'manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir() if p.suffix in ['.png','.pdf','.csv']},indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]))

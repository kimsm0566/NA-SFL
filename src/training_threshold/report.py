"""Roundwise 2x2 evaluation, budgets, selected entropy and virtual TTA."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from training_threshold.metrics import rows

OLD=Path('/workspace/HSFL/src/results/20261125_lightweight_aux_gpu1_attempt03/recovery_01')

def assemble(run,tau,n):
    accuracy=pd.read_csv(run/'training_accuracy.csv',float_precision='round_trip')
    result=[];ent=[]
    for rid in range(1,n+1):
        timing=accuracy.iloc[rid-1];assert int(timing['round'])==rid
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
            for r in rows(x,rid):
                r.update(training_threshold=tau,cumulative_virtual_s=float(timing.cumulative_training_fedavg_s))
                result.append(r)
        with np.load(run/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
            h=np.clip(x['entropy'].astype(float)/math.log(10),0,1);chosen=x['selected'];client=x['client_id']
            for cid in [-1,*range(10)]:
                mask=np.ones(len(h),bool) if cid==-1 else client==cid
                for scope,sample in [('all',mask),('selected',mask&chosen),('unselected',mask&~chosen)]:
                    v=h[sample]
                    ent.append(dict(training_threshold=tau,round=rid,client_id=cid,scope=scope,count=int(len(v)),
                        mean=float(v.mean()) if len(v) else None,median=float(np.median(v)) if len(v) else None,
                        p10=float(np.quantile(v,.1)) if len(v) else None,p90=float(np.quantile(v,.9)) if len(v) else None,
                        fraction_gt_train_threshold=float((v>tau).mean()) if len(v) else None,
                        histogram=np.histogram(v,bins=100,range=(0,1))[0].tolist()))
    return result,ent

def report(root,group,n):
    output=root/group/'comparison';output.mkdir(exist_ok=False)
    baseline=OLD/group/'seed42/MLP128';new=root/group/'seed42/MLP128'
    allrows=[];entropy=[];summaries=[];budget=[];ttas=[]
    for tau,run in [(.5,baseline),(.05,new)]:
        rr,ee=assemble(run,tau,n);allrows+=rr;entropy+=ee
        cr=pd.read_csv(run/'controller_rounds.csv');cr['training_threshold']=tau
        d=pd.read_csv(run/'controller_decisions.csv')
        merged=cr.merge(d[['observed_round','client_id','b_raw','b_previous','b_ema','b_applied','next_transmission_ratio']],
            left_on=['round','client_id'],right_on=['observed_round','client_id'],validate='one_to_one')
        budget.append(merged)
        tx=pd.read_csv(run/'sd_transmission_per_round.csv');systems=pd.read_csv(run/'system_rounds.csv')
        for eval_tau in [.05,.5]:
            r=[x for x in rr if x['client_id']==-1 and x['evaluation_threshold']==eval_tau]
            final=r[-1];last=r[-min(10,n):]
            summaries.append(dict(training_threshold=tau,evaluation_threshold=eval_tau,rounds=n,
                final_EE=final['early_exit_accuracy'],last10_EE=float(np.mean([x['early_exit_accuracy'] for x in last])),
                final_full_server=final['full_server_accuracy'],final_local=final['local_only_accuracy'],
                final_offload=final['server_offloading_ratio'],final_server_gain=final['server_corrects_aux_errors'],
                final_server_loss=final['server_breaks_aux_correct'],final_server_net=final['server_net_correct'],
                virtual_s=final['cumulative_virtual_s'],sd_GB=float(tx.sd_upload_bytes.sum()/1e9),
                gradient_GB=float(tx.gradient_download_bytes.sum()/1e9),
                last20_completion_s=float(systems.round_completion_time.tail(20).mean()),
                last20_sync_idle_s=float(systems.mean_synchronization_idle_s.tail(20).mean())))
            for target in [70,75,80,85]:
                for consecutive in [1,3]:
                    start=next((i for i in range(len(r)-consecutive+1) if all(x['early_exit_accuracy']>=target for x in r[i:i+consecutive])),None)
                    ttas.append(dict(training_threshold=tau,evaluation_threshold=eval_tau,target=target,consecutive=consecutive,
                        round=r[start]['round'] if start is not None else None,
                        virtual_s=r[start]['cumulative_virtual_s'] if start is not None else None,
                        confirmation_round=r[start+consecutive-1]['round'] if start is not None else None))
    data=pd.DataFrame(allrows);data.to_csv(output/'dual_evaluation.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False);pd.DataFrame(ttas).to_csv(output/'tta.csv',index=False)
    pd.concat(budget).to_csv(output/'budgets.csv',index=False)
    (output/'training_selected_entropy.json').write_text(json.dumps(entropy,allow_nan=False)+'\n')
    system=data[data.client_id==-1]
    for metric,xcol,name,ylabel in [('early_exit_accuracy','round','early_exit_accuracy_vs_round','Early-Exit accuracy (%)'),
        ('early_exit_accuracy','cumulative_virtual_s','early_exit_accuracy_vs_time','Early-Exit accuracy (%)'),
        ('server_offloading_ratio','round','offloading_vs_round','Server offloading ratio'),
        ('server_net_correct','round','server_contribution_vs_round','Net correct vs Local-only (samples)')]:
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
        for (train,ev),r in system.groupby(['training_threshold','evaluation_threshold']):
            ax.plot(r[xcol],r[metric],label=f'train={train:g} / eval={ev:g}')
        ax.set(xlabel='Round' if xcol=='round' else 'Virtual training + aggregation (s)',ylabel=ylabel)
        ax.grid(alpha=.25);ax.legend();ax.set_title(f'MLP128 seed42 | {n} rounds | fixed shared Test ownership')
        for ext in ['png','pdf']:fig.savefig(output/f'{name}.{ext}',dpi=150)
        plt.close(fig)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='passed',rounds=n,summary=summaries,artifacts=len(manifest)),indent=2))

if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))

"""Compare fresh max variants to completed D-only and original E multiply."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main(root):
    out=root/'baseline_comparison';out.mkdir();src=Path('/workspace/HSFL/src/results')
    frames={};rows=[];inputs={}
    def add(label,seed,path):
        acc=path/'training_accuracy.csv';tx=path/'sd_transmission_per_round.csv'
        for p in (acc,tx):inputs[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        a=pd.read_csv(acc);t=pd.read_csv(tx);a['actual_sd_ratio']=t.selected_samples/t.original_samples
        frames[label,seed]=a
        rows.append(dict(method=label,seed=seed,final_accuracy=float(a.server_test_accuracy.iloc[-1]),last10_accuracy=float(a.server_test_accuracy.tail(10).mean()),
            virtual_s=float(a.cumulative_training_fedavg_s.iloc[-1]),sd_GB=float(t.sd_upload_bytes.sum()/1e9)))
    for seed in (42,43,44):
        for k in ('D0','D1','D2','D3'):
            add('max(C,'+k+')',seed,root/'main'/f'seed{seed}'/k)
            add(k+' alone',seed,src/'20261119_phase_d_budget/main'/f'seed{seed}'/k)
    add('C x D0 (original E)',42,src/'20261118_adaptive_sd_network/main/E')
    pd.DataFrame(rows).to_csv(out/'summary_by_seed.csv',index=False)
    artifacts={}
    for metric,xcol in [('server_test_accuracy','round'),('server_test_accuracy','cumulative_training_fedavg_s'),('actual_sd_ratio','round')]:
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for ax,k in zip(axes.flat,('D0','D1','D2','D3')):
            labels=['max(C,'+k+')',k+' alone']+(['C x D0 (original E)'] if k=='D0' else [])
            for label in labels:
                own=[a for (l,s),a in frames.items() if l==label];y=np.stack([a[metric].to_numpy() for a in own]);x=np.stack([a[xcol].to_numpy() for a in own]).mean(0)
                mean=y.mean(0);ax.plot(x,mean,label=label+(' (seed42 only)' if len(own)==1 else ' (3 seeds)'))
                if len(own)>1:
                    sd=y.std(0,ddof=1);ax.fill_between(x,mean-sd,mean+sd,alpha=.13)
            ax.set(title=k,xlabel='Round' if xcol=='round' else 'Mean virtual training+FedAvg+model transfer s',ylabel='Test accuracy (%)' if metric=='server_test_accuracy' else 'Actual SD fraction')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('Max combination vs completed baselines; GPU1 max / GPU0 baselines; virtual costs identical')
        fig.tight_layout();name=metric+'_vs_'+xcol
        for ext in ('png','pdf'):
            p=out/(name+'.'+ext);fig.savefig(p,dpi=150);artifacts[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
        plt.close(fig)
    (out/'manifest.json').write_text(json.dumps(dict(inputs=inputs,artifacts=artifacts,time_alignment='mean time at matched rounds; original E seed42 only; no paired three-seed inference for E'),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)

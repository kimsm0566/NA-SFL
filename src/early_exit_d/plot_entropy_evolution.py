"""Recorded training-visit entropy distributions; Test tails remain separate."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter


def main():
    root=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')
    assert json.loads((root/'status.json').read_text())['status']=='completed'
    out=root/'main/comparison/entropy_distributions';out.mkdir(exist_ok=False)
    bins=np.linspace(0,1,101);stats=[];client_stats=[];hist={};samples={};hashes={}
    chosen=[1,5,10,25,50,100]
    for method in ['A0','A1','A2']:
        run=root/'main/seed42'/method;hist[method]=[]
        test=pd.read_csv(run/'training_accuracy.csv',float_precision='round_trip')
        for rid in range(1,101):
            p=run/'auxiliary_samples'/f'round{rid:02d}.npz'
            hashes[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p) as raw:
                h=np.clip(raw['entropy'].astype(float)/math.log(10),0,1)
                ids=raw['client_id'].copy()
                assert len(h)==30000 and np.isfinite(h).all()
                assert (raw['round']==rid).all()
            counts,_=np.histogram(h,bins)
            assert counts.sum()==len(h)
            hist[method].append(counts/len(h))
            q=np.quantile(h,[.1,.25,.5,.75,.9,.95,.98,.99])
            r=dict(method=method,round=rid,visits=len(h),mean=float(h.mean()),
                **{name:float(x) for name,x in zip(['p10','p25','p50','p75','p90','p95','p98','p99'],q)},
                **{f'train_gt_{t:.1f}':float((h>t).mean()) for t in [.1,.2,.3,.4,.5,.6,.7]},
                test_gt_0_5=float(test.iloc[rid-1].server_offloading_ratio))
            stats.append(r)
            for cid in range(10):
                own=h[ids==cid]
                client_stats.append(dict(method=method,round=rid,client_id=cid,mean=float(own.mean()),
                    p50=float(np.median(own)),p90=float(np.quantile(own,.9)),gt_0_5=float((own>.5).mean())))
            if method=='A2' and rid in chosen:samples[rid]=h.copy()
        hist[method]=np.asarray(hist[method])
    df=pd.DataFrame(stats);df.to_csv(out/'round_entropy_summary.csv',index=False)
    pd.DataFrame(client_stats).to_csv(out/'client_round_entropy_summary.csv',index=False)
    np.savez_compressed(out/'training_entropy_histograms.npz',bins=bins,**hist)
    fig,axs=plt.subplots(3,1,figsize=(11.5,9),sharex=True,sharey=True)
    for ax,method in zip(axs,['A0','A1','A2']):
        im=ax.imshow(np.maximum(hist[method].T,1e-12),origin='lower',aspect='auto',
            extent=(.5,100.5,0,1),cmap='magma',norm=LogNorm(vmin=1/30000,vmax=1))
        ax.axhline(.5,color='#00e5ff',ls='--',lw=1.1)
        ax.set(title=method,ylabel='Normalized entropy H')
    axs[-1].set_xlabel('Observed training round')
    fig.suptitle('Training-visit Auxiliary entropy | 30,000 pre-Aux-update scores per round | NOT Test entropy',fontsize=11)
    fig.subplots_adjust(left=.08,right=.87,bottom=.08,top=.92,hspace=.32)
    cax=fig.add_axes([.9,.13,.018,.73]);bar=fig.colorbar(im,cax=cax)
    bar.set_label('Share per 0.01 entropy bin (log color scale)');bar.ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=2))
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    save(fig,'entropy_by_round_heatmaps')
    fig,axs=plt.subplots(2,3,figsize=(13,7.3),sharex=True,sharey=True)
    for ax,rid in zip(axs.flat,chosen):
        h=samples[rid]
        ax.hist(h,bins=np.linspace(0,1,51),weights=np.full(len(h),100/len(h)),histtype='step',lw=1.8,log=True,color='#0072b2')
        ax.axvline(.5,color='#d55e00',ls='--',label='H=0.5')
        ax.set(title=f'R{rid} | median={np.median(h):.3f} | H>0.5: {100*(h>.5).mean():.2f}%',
            xlim=(0,1),ylim=(.002,110),xlabel='Normalized entropy H',ylabel='Training visits per bin (%) [log]')
        ax.grid(alpha=.15)
    axs[0,0].legend()
    fig.suptitle('A2 recorded TRAINING entropy distributions | 0.02-wide bins | NOT Test distributions',fontsize=11)
    fig.tight_layout();save(fig,'A2_selected_round_distributions')
    a=df[df.method=='A2']
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for q in ['p50','p75','p90','p95','p98']:
        axs[0].plot(a['round'],a[q],label=q)
    axs[0].axhline(.5,color='black',ls='--',lw=1)
    axs[0].set(xlabel='Round',ylabel='Normalized training entropy',title='A2 training quantiles',ylim=(0,1))
    for t in [.1,.2,.3,.4,.5]:axs[1].plot(a['round'],a[f'train_gt_{t:.1f}'],label=f'TRAIN H>{t:.1f}')
    axs[1].plot(a['round'],a.test_gt_0_5,color='black',ls='--',lw=2,label='TEST H>0.5 (measured)')
    axs[1].set(xlabel='Round',ylabel='Sample fraction',title='A2 threshold exceedance: training vs recorded Test',ylim=(0,1))
    axs[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axs:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();save(fig,'A2_quantiles_and_threshold_tails')
    review=dict(status='passed',training_rounds=300,training_visits=9000000,source_sha256=hashes,
        definition='Normalized H=raw entropy/log10, original visits before each Auxiliary optimizer update; local training backbones evolve within round; all30k visits, not selected-only.',
        limitation='Full Test entropy/logits not recorded and checkpoints absent: cannot reconstruct Test distributions or Test offload/accuracy at other thresholds. Only measured Test H>.5 counters available.',
        artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'review.json').write_text(json.dumps(review,indent=2))
    print(a[a['round'].isin(chosen)][['round','mean','p50','p90','p95','p98','train_gt_0.1','train_gt_0.2','train_gt_0.5','test_gt_0_5']].to_string(index=False))
    print(out)


if __name__=='__main__':main()

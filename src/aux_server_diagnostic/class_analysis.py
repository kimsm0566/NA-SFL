"""High-entropy ground-truth class mix relative to each Client train prior."""
import numpy as np
import pandas as pd


def association(labels,clients,entropy,counts,rid,scope):
    labels=np.asarray(labels);clients=np.asarray(clients);entropy=np.asarray(entropy)
    assert labels.shape==clients.shape==entropy.shape and np.isfinite(entropy).all()
    rows=[];summary=[]
    for cid,train in enumerate(np.asarray(counts)):
        train=np.asarray(train);prior=train/train.sum()
        mask=clients==cid;high=mask&(entropy>.5)
        high_counts=np.bincount(labels[high],minlength=10)
        all_counts=np.bincount(labels[mask],minlength=10)
        order=np.argsort(-train,kind='stable');rank=np.empty(10,dtype=int);rank[order]=np.arange(1,11)
        for k in range(10):
            share=float(high_counts[k]/high.sum()) if high.sum() else None
            rows.append(dict(scope=scope,round=rid,client_id=cid,class_id=k,train_count=int(train[k]),
                train_fraction=float(prior[k]),local_frequency_rank=int(rank[k]),evaluation_class_count=int(all_counts[k]),
                high_entropy_count=int(high_counts[k]),high_entropy_total=int(high.sum()),
                high_entropy_class_fraction=share,
                high_rate_in_class=float(high_counts[k]/all_counts[k]) if all_counts[k] else None,
                enrichment_vs_train=share/prior[k] if share is not None and prior[k]>0 else None))
        summary.append(dict(scope=scope,round=rid,client_id=cid,dominant_class=int(order[0]),
            dominant_train_fraction=float(prior[order[0]]),high_entropy_total=int(high.sum()),
            dominant_high_count=int(high_counts[order[0]]),
            dominant_high_fraction=float(high_counts[order[0]]/high.sum()) if high.sum() else None))
    return pd.DataFrame(rows),pd.DataFrame(summary)


def plot_class_mix(table,out,scope):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.colors import TwoSlopeNorm
    names=['plane','auto','bird','cat','deer','dog','frog','horse','ship','truck']
    fig,axs=plt.subplots(1,3,figsize=(15.5,5))
    for ax,key,title in zip(axs,['train_fraction','high_entropy_class_fraction','enrichment_vs_train'],
        ['Client training class proportions','High-H (>0.5) sample class proportions','Enrichment relative to training prior (log2)']):
        matrix=table.pivot(index='client_id',columns='class_id',values=key).to_numpy()
        if key=='enrichment_vs_train':
            matrix=np.where(np.isfinite(matrix),np.log2(np.maximum(matrix,1e-4)),np.nan)
            im=ax.imshow(matrix,cmap='RdBu_r',norm=TwoSlopeNorm(0,vmin=-4,vmax=4),aspect='auto')
            fig.colorbar(im,ax=ax,shrink=.7,label='log2(high-H share / train share)')
        else:
            im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=1,aspect='auto')
            bar=fig.colorbar(im,ax=ax,shrink=.7);bar.ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set(title=title,xticks=range(10),xticklabels=names,yticks=range(10),
            yticklabels=[f'C{i}' for i in range(10)])
        ax.tick_params(axis='x',rotation=45)
    fig.suptitle(f'A2 R100 {scope}: ground-truth classes, not predicted classes',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'R100_{scope}_high_entropy_class_mix.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

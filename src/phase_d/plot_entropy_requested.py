"""Observed normalized entropy: identical D2/D3 R1, D2 R5/R10; no new learning."""
from pathlib import Path
import json
import hashlib
import math
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SRC=Path('/workspace/HSFL/src');BASE=SRC/'results/20261119_phase_d_budget';NAME='20261119_phase_d_entropy_r1_r5_r10'
EDGES=np.linspace(0,1,257);CENTERS=(EDGES[:-1]+EDGES[1:])/2
COLORS={1:'#507eb5',5:'#df9339',10:'#309c83'}
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists()
    assert read(BASE/'status.json')['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True);(root/'source').mkdir();shutil.copyfile(__file__,root/'source'/Path(__file__).name)
    inputs={};values={};stats={};rows=[]
    def keep(p):inputs[str(p.relative_to(SRC))]=sha(p);return p
    for seed in (42,43,44):
        with np.load(keep(BASE/f'main/seed{seed}/D2/auxiliary_samples/round01.npz')) as a,np.load(keep(BASE/f'main/seed{seed}/D3/auxiliary_samples/round01.npz')) as b:
            for key in a.files:assert np.array_equal(a[key],b[key]),(seed,key)
        for rid in (1,5,10):
            p=BASE/f'main/seed{seed}/D2';j=read(keep(p/'entropy'/f'round{rid:02d}.json'))['clients']
            with np.load(keep(p/'auxiliary_samples'/f'round{rid:02d}.npz')) as a:
                h=np.clip(a['entropy'].astype(float)/math.log(10),0,1);cids=a['client_id'].copy()
            assert len(h)==30000
            for cid in range(10):
                x=h[cids==cid];s=j[cid];assert len(x)==3000
                hist=np.histogram(x,bins=EDGES)[0];assert hist.tolist()==s['histogram']
                assert int((x>s['threshold']).sum())==s['high_entropy_count']
                values[seed,rid,cid]=x;stats[seed,rid,cid]=s
                rows.append(dict(seed=seed,round=rid,client_id=cid,samples=len(x),mean=float(x.mean()),median=float(np.median(x)),q10=float(np.quantile(x,.1)),q90=float(np.quantile(x,.9)),
                    otsu_threshold=s['threshold'],r1_reference_threshold=s['reference_threshold'],above_threshold_percent=100*s['high_entropy_ratio'],separation=s['separation'],
                    fallback=s['fallback'],weak_or_unimodal=s['weak_or_unimodal']))
    df=pd.DataFrame(rows);df.to_csv(root/'entropy_by_client_seed_round.csv',index=False)
    summary=[]
    for rid in (1,5,10):
        x=np.concatenate([values[seed,rid,cid] for seed in (42,43,44) for cid in range(10)]);g=df[df['round']==rid]
        summary.append(dict(round=rid,samples=len(x),mean=float(x.mean()),median=float(np.median(x)),mean_client_threshold=float(g.otsu_threshold.mean()),
            min_client_threshold=float(g.otsu_threshold.min()),max_client_threshold=float(g.otsu_threshold.max()),above_own_client_threshold_percent=float(g.above_threshold_percent.mean())))
    pd.DataFrame(summary).to_csv(root/'entropy_summary.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
    artifacts={}
    def save(fig,name):
        artifacts[name]={}
        for ext in ('png','pdf'):
            p=root/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');artifacts[name][ext]=dict(path=p.name,sha256=sha(p))
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),sharex=True,sharey=True)
    for ax,s in zip(axes,summary):
        rid=s['round'];x=np.concatenate([values[seed,rid,cid] for seed in (42,43,44) for cid in range(10)])
        #32 bins for the overview only; actual Controller and detailed plots retain256bins.
        ax.hist(x,bins=np.linspace(0,1,33),weights=np.full(len(x),100/len(x)),color=COLORS[rid],alpha=.65,edgecolor='white',lw=.4)
        ax.axvline(s['mean_client_threshold'],color='#b84343',ls='--',lw=1.8,label='Mean Client Otsu threshold')
        ax.set(title=('R1: D2 = D3' if rid==1 else f'R{rid}: D2'),xlabel='Normalized entropy',xlim=(0,1));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
        ax.text(.97,.96,f'Mean H = {s["mean"]:.3f}\nMedian H = {s["median"]:.3f}\nMean threshold = {s["mean_client_threshold"]:.3f}\nAbove own threshold = {s["above_own_client_threshold_percent"]:.1f}%',ha='right',va='top',transform=ax.transAxes,fontsize=9,
            bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#dddddd',alpha=.95))
    axes[0].set_ylabel('Original visits per display bin (%)');axes[0].legend(loc='upper left',fontsize=8,frameon=False)
    fig.suptitle('D2 entropy distributions: all 10 Clients x 3 seeds (90,000 original visits / round)',fontweight='bold',fontsize=14,y=1.02)
    fig.tight_layout();fig.text(.5,-.035,'32 display bins; Controller uses256 fixed bins per Client. Dashed line is the mean of30 separate thresholds, not pooled Otsu.\nR1 D2/D3 raw logits and entropy match exactly. All scores are full-original-batch, pre-step Aux predictions.',ha='center',fontsize=9,color='#555555');save(fig,'entropy_overview')
    for seed in (42,43,44):
        fig,axes=plt.subplots(3,3,figsize=(13.5,9),sharex=True)
        for i,cid in enumerate((0,3,7)):
            for j,rid in enumerate((1,5,10)):
                ax=axes[i,j];x=values[seed,rid,cid];s=stats[seed,rid,cid]
                ax.bar(CENTERS,np.histogram(x,bins=EDGES)[0]*100/len(x),width=1/256,color=COLORS[rid],alpha=.7,linewidth=0)
                if rid!=1:ax.axvline(stats[seed,1,cid]['threshold'],color='#777777',ls=':',lw=1.5,label='R1 reference (D3 threshold)')
                ax.axvline(s['threshold'],color='#ba4141',ls='--',lw=1.8,label='Current D2 Otsu threshold')
                ax.set(title=f'C{cid} {"slow" if cid==0 else "medium" if cid==3 else "fast"} | R{rid}',xlim=(0,1),xlabel='Normalized entropy',ylabel='Visits / fixed bin (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
                ax.text(.98,.96,f'tau={s["threshold"]:.3f}\np={100*s["high_entropy_ratio"]:.1f}%',transform=ax.transAxes,ha='right',va='top',fontsize=9,
                    bbox=dict(boxstyle='round,pad=.25',facecolor='white',edgecolor='#dddddd',alpha=.9))
        axes[0,2].legend(loc='upper left',fontsize=7,frameon=False)
        fig.suptitle(f'Seed{seed}: Client-level entropy and Otsu thresholds (3,000 visits / panel)',fontweight='bold',fontsize=14,y=1.015)
        fig.tight_layout();fig.text(.5,-.025,'All panels show D2 distributions. R1 is also exactly D3 R1. Gray R1 reference is an overlay, not a later D3 distribution.\nObserved round statistics affect future budgets only; R1/R2 are full-SD warm-up. Histograms retain Controller256bins.',ha='center',fontsize=9,color='#555555');save(fig,f'entropy_clients_seed{seed}')
    assert all(sha(SRC/p)==h for p,h in inputs.items())
    result=dict(status='completed',summary=summary,artifacts=artifacts,inputs=inputs,source_sha256=sha(root/'source'/Path(__file__).name),
        r1_d2_d3_logits_entropy_and_all_npz_arrays_exact=True,controller_bins=256,overview_display_bins=32,
        distributions='all original visits, pre-step detached Aux normalized entropy',pooled_threshold_not_used=True,
        no_new_training_or_evaluation=True,old_inputs_preserved=True)
    (root/'manifest.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(dict(status='completed',summary=summary)),flush=True)
if __name__=='__main__':main()

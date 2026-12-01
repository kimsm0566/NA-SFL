"""Completed Phase D actual selected SD ratios; all original visits denominator."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SRC=Path('/workspace/HSFL/src');BASE=SRC/'results/20261119_phase_d_budget';NAME='20261119_phase_d_transmission_ratio'
LABELS={'D0':'Global / fixed 0.5','D1':'Client / fixed 0.5','D2':'Client / dynamic Otsu','D3':'Client / reference Otsu'}
COLORS=dict(zip(LABELS,['#3479b9','#dc8732','#349f7a','#a263b0']))
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists()
    assert read(BASE/'status.json')['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True);(root/'source').mkdir();shutil.copyfile(__file__,root/'source'/Path(__file__).name)
    inputs={};rounds=[];clients=[]
    for seed in (42,43,44):
        for policy in LABELS:
            p=BASE/f'main/seed{seed}'/policy
            for name in ('sd_transmission_per_round.csv','sd_transmission_client_round.csv'):inputs[str((p/name).relative_to(SRC))]=sha(p/name)
            a=pd.read_csv(p/'sd_transmission_per_round.csv',float_precision='round_trip');c=pd.read_csv(p/'sd_transmission_client_round.csv',float_precision='round_trip')
            assert a['round'].tolist()==list(range(1,21)) and len(c)==200
            assert (a.original_samples==30000).all() and (c.original_samples==3000).all()
            assert np.allclose(a.actual_sd_ratio,a.selected_samples/a.original_samples)
            assert np.allclose(c.actual_sd_ratio,c.selected_samples/c.original_samples)
            grouped=c.groupby('round')[['original_samples','selected_samples']].sum()
            assert np.array_equal(grouped.selected_samples.to_numpy(),a.selected_samples.to_numpy())
            assert (a.loc[a['round']<=2,'actual_sd_ratio']==1).all()
            for _,r in a.iterrows():rounds.append(dict(seed=seed,policy=policy,round=int(r['round']),selected_samples=int(r.selected_samples),original_samples=int(r.original_samples),actual_percent=float(100*r.selected_samples/r.original_samples)))
            for _,r in c.iterrows():clients.append(dict(seed=seed,policy=policy,round=int(r['round']),client_id=int(r.client_id),selected_samples=int(r.selected_samples),original_samples=int(r.original_samples),actual_percent=float(100*r.selected_samples/r.original_samples)))
    raw=pd.DataFrame(rounds);cr=pd.DataFrame(clients);agg=raw.groupby(['policy','round']).actual_percent.agg(['mean','std']).reset_index()
    raw.to_csv(root/'ratio_by_seed_round.csv',index=False);cr.to_csv(root/'ratio_by_client_seed_round.csv',index=False);agg.to_csv(root/'ratio_mean_std.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
    artifacts={}
    def save(fig,name):
        artifacts[name]={}
        for ext in ('png','pdf'):
            p=root/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');artifacts[name][ext]=dict(path=p.name,sha256=sha(p))
        plt.close(fig)
    def axes_style(ax):
        ax.set(xlim=(.7,20.3),ylim=(0,105),xticks=[1,5,10,15,20],xlabel='Round',ylabel='Actually transmitted SD (%)')
        ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    fig,ax=plt.subplots(figsize=(11.5,6))
    for policy,label in LABELS.items():
        g=agg[agg.policy==policy];x=g['round'].to_numpy();y=g['mean'].to_numpy();sd=g['std'].to_numpy()
        ax.plot(x,y,label=policy+'  '+label,color=COLORS[policy],lw=2.4,marker='o',ms=4)
        ax.fill_between(x,y-sd,y+sd,color=COLORS[policy],alpha=.13)
    axes_style(ax);ax.set_title('Phase D: actual SD transmission ratio by round\nMean +/- sample SD over seeds 42, 43, 44',pad=12)
    ax.legend(frameon=False,fontsize=10,loc='upper right');ax.axvspan(.7,2.05,color='#e9edf2',alpha=.3,zorder=0)
    fig.text(.5,-.015,'All 10 clients summed: selected samples / 30,000 original visits each round. R1-R2: 100% warm-up.\nActual ratios include per-batch ceil rounding; shaded bands are seed SD, not confidence intervals.',ha='center',fontsize=9,color='#555555')
    fig.tight_layout();save(fig,'sd_ratio_comparison')
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True,sharey=True)
    for ax,(policy,label) in zip(axes.flat,LABELS.items()):
        g=cr[cr.policy==policy].groupby(['client_id','round']).actual_percent.mean().reset_index()
        if policy=='D0':
            reference=g[g.client_id==0].actual_percent.to_numpy()
            assert all(np.allclose(reference,g[g.client_id==i].actual_percent.to_numpy()) for i in range(10))
            ax.plot(range(1,21),reference,lw=2.3,color=COLORS[policy],label='All 10 clients (identical ratio)')
        else:
            for cid,group in g.groupby('client_id'):
                ax.plot(group['round'],group.actual_percent,lw=1.5,label=f'C{cid}',color=plt.get_cmap('tab10')(int(cid)))
        axes_style(ax);ax.set_title(policy+'  '+label);ax.tick_params(labelleft=True,labelbottom=True)
        ax.legend(frameon=False,ncol=5 if policy!='D0' else 1,fontsize=8,loc='upper right')
        last=agg[(agg.policy==policy)&(agg['round']==20)].iloc[0]
        ax.text(.98,.05,f'R20 overall mean: {last["mean"]:.1f}%',ha='right',transform=ax.transAxes,fontsize=10,
            bbox=dict(boxstyle='round,pad=.3',facecolor='white',edgecolor='#dddddd'))
    fig.suptitle('Client-specific SD ratios | each Client curve averaged across 3 seeds',fontsize=15,fontweight='bold',y=1.01)
    fig.tight_layout();fig.text(.5,-.02,'C0-C2: slow links, C3-C6: medium, C7-C9: fast. C time-balancing controller is OFF.\nThe denominator is 3,000 original visits per Client per round; network groups do not directly set D budgets.',ha='center',fontsize=9,color='#555555');save(fig,'sd_ratio_client_panels')
    assert all(sha(SRC/p)==h for p,h in inputs.items())
    result=dict(status='completed',artifacts=artifacts,inputs=inputs,source_sha256=sha(root/'source'/Path(__file__).name),
        definition='actual selected samples / all original visits, not nominal budget; per-round all10Clients and per-Client panels',seeds=[42,43,44],std_ddof=1,
        round20=agg[agg['round']==20].to_dict('records'),new_training_or_evaluation=False,old_inputs_preserved=True)
    (root/'manifest.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(dict(status='completed',round20=result['round20'])))
if __name__=='__main__':main()

"""Plot applied C/D per Client and round; never confuse next-round decisions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    root=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')
    assert json.loads((root/'status.json').read_text())['status']=='completed'
    out=root/'main/comparison/cd_budget_diagnostics';out.mkdir(exist_ok=False)
    names={'A0':'Original D + Mix80','A1':'New D + Mix80','A2':'New D + Entropy Top100'}
    frames={};source_hashes={}
    for method in names:
        run=root/'main/seed42'/method
        p=run/'controller_rounds.csv';df=pd.read_csv(p,float_precision='round_trip')
        dec=pd.read_csv(run/'controller_decisions.csv',float_precision='round_trip')
        assert len(df)==1000 and not df.duplicated(['round','client_id']).any()
        assert sorted(df['round'].unique())==list(range(1,101))
        for rid,g in df.groupby('round'):
            g=g.sort_values('client_id');plan=json.loads((run/f'plan_round{rid:02d}.json').read_text())
            assert np.allclose(g.c_proposed_budget,plan['a'],rtol=0,atol=1e-14)
            assert np.allclose(g.final_applied_budget,plan['rates'],rtol=0,atol=1e-14)
            if rid<=2:assert (g.d1_proposed_budget==1).all() and (g.final_applied_budget==1).all()
            else:
                previous=dec[dec.applies_to_round==rid].sort_values('client_id')
                assert len(previous)==10
                assert np.allclose(g.d1_proposed_budget,previous.b_applied,rtol=0,atol=1e-14)
                assert np.allclose(g.final_applied_budget,np.maximum(g.c_proposed_budget,g.d1_proposed_budget),rtol=0,atol=1e-14)
            assert (g.observed_through_round==rid-1).all()
            expected=(23*np.ceil(128*g.final_applied_budget)+np.ceil(56*g.final_applied_budget))/3000
            assert np.allclose(g.effective_ratio,expected,rtol=0,atol=1e-14)
        df=df.rename(columns={'c_proposed_budget':'C','d1_proposed_budget':'D',
            'final_applied_budget':'final_budget','effective_ratio':'actual_ratio'})
        df['method']=method;frames[method]=df
        for f in [p,run/'controller_decisions.csv']:
            source_hashes[str(f.relative_to(root))]=hashlib.sha256(f.read_bytes()).hexdigest()
    allrows=pd.concat(frames.values(),ignore_index=True)
    allrows[['method','round','client_id','network_tier','C','D','final_budget','actual_ratio']].to_csv(out/'client_round_applied_budgets.csv',index=False)
    curves=[('C','C: time budget','#0072b2','-'),('D','D: learning budget','#d55e00','-'),
            ('final_budget','Final: max(C, D)','#009e73','--'),('actual_ratio','Actual: ceil(rB)','#6b3fa0',':')]
    def draw(ax,g,title):
        means=g.groupby('round')[[x[0] for x in curves]].mean()
        for key,label,color,style in curves:
            ax.plot(means.index,means[key],label=label,color=color,ls=style,lw=1.7 if key in ['C','D'] else 1.3)
        ax.axvspan(.5,2.5,color='#aaaaaa',alpha=.18)
        ax.axhline(.1,color='#888888',ls=':',lw=.8)
        ax.set(title=title,xlim=(1,100),ylim=(-.025,1.045),ylabel='Mean applied budget')
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(alpha=.18)
    fig,axs=plt.subplots(3,1,figsize=(11.5,9),sharex=True,sharey=True)
    for ax,(method,df) in zip(axs,names.items()):draw(ax,frames[method],f'{method}: {df} | mean over 10 Clients')
    axs[0].legend(loc='upper right',ncol=2,fontsize=9)
    axs[-1].set_xlabel('Applied training round')
    fig.suptitle('C / D / final transmission budgets | shaded R1-R2: full-SD warm-up',fontsize=12)
    fig.tight_layout()
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    save(fig,'cd_budget_mean_all_methods')
    summaries=[]
    for method,df in frames.items():
        fig,axs=plt.subplots(3,1,figsize=(11.5,9),sharex=True,sharey=True)
        for ax,tier,title in zip(axs,['slow','medium','fast'],['Slow: IDs 0-2, 9-11 Mbps','Medium: IDs 3-6, 45-55 Mbps','Fast: IDs 7-9, 90-110 Mbps']):
            g=df[df.network_tier==tier];draw(ax,g,title)
            last=g[g['round']>=81]
            summaries.append(dict(method=method,tier=tier,rounds='81-100',
                **{k:float(last[k].mean()) for k in ['C','D','final_budget','actual_ratio']},
                C_dominant_fraction=float((last.C>last.D+1e-12).mean()),
                D_dominant_fraction=float((last.D>last.C+1e-12).mean()),
                tie_fraction=float((abs(last.D-last.C)<=1e-12).mean())))
        axs[0].legend(loc='upper right',ncol=2,fontsize=9)
        axs[-1].set_xlabel('Applied training round')
        fig.suptitle(f'{method}: {names[method]} | group means; R1-R2 full-SD warm-up',fontsize=12)
        fig.tight_layout();save(fig,f'{method}_cd_budget_by_network_tier')
    fig,axs=plt.subplots(3,3,figsize=(14,8.8),sharex=True,sharey=True)
    for row,(method,df) in enumerate(frames.items()):
        for col,key in enumerate(['C','D','final_budget']):
            ax=axs[row,col];matrix=df.pivot(index='client_id',columns='round',values=key)
            im=ax.imshow(matrix,aspect='auto',origin='lower',vmin=0,vmax=1,cmap='viridis',extent=(.5,100.5,-.5,9.5))
            ax.set_title(f'{method}: {key}');ax.set_yticks(range(10))
            if col==0:ax.set_ylabel('Client ID')
            if row==2:ax.set_xlabel('Applied training round')
    fig.subplots_adjust(right=.9,hspace=.35,wspace=.14)
    cax=fig.add_axes([.925,.13,.015,.73]);bar=fig.colorbar(im,cax=cax)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1));bar.set_label('Applied budget')
    save(fig,'client_budget_heatmaps')
    pd.DataFrame(summaries).to_csv(out/'last20_group_summary.csv',index=False)
    review=dict(status='passed',client_round_rows=3000,source_sha256=source_hashes,
        semantics='Values actually applied in round t; D comes from decision with applies_to_round=t. Means are taken after per-Client MAX.',
        warmup='R1/R2 final=1; C already updates so R2 C can be below1, masked by D=1.',
        units='dimensionless fraction, shown as percent; actual ratio includes ceil128/56; not bytes',
        artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'review.json').write_text(json.dumps(review,indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(out)


if __name__=='__main__':main()

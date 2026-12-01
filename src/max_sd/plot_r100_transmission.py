"""Read-only scientific plots of actual SD and applied C/D proposals."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC=Path('/workspace/HSFL/src')
BASE=SRC/'results/20261120_max_sd_r100/main/seed42'
OUT=SRC/'results/20261121_max_sd_r100_transmission_components'
COLORS=['#3479b9','#dc8732','#349f7a','#a263b0']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def count(rate):return 23*math.ceil(128*rate)+math.ceil(56*rate)

def main():
    physical=Path('/mnt/data/sunmin/HSFL_results')/OUT.name
    assert not OUT.exists() and not physical.exists()
    physical.mkdir();OUT.symlink_to(physical,target_is_directory=True)
    inputs={};tables=[];clients=[];summary=[];artifacts={}
    for policy in ('D0','D1','D2','D3'):
        root=BASE/policy
        names=['controller_rounds.csv','sd_transmission_per_round.csv','sd_transmission_client_round.csv']
        paths=[root/n for n in names]
        for p in paths:inputs[str(p)]=sha(p)
        c,t,raw=[pd.read_csv(p,float_precision='round_trip') for p in paths]
        assert len(c)==len(raw)==1000 and len(t)==100
        c=c.sort_values(['round','client_id']).reset_index(drop=True)
        raw=raw.sort_values(['round','client_id']).reset_index(drop=True)
        assert (c[['round','client_id']].to_numpy()==raw[['round','client_id']].to_numpy()).all()
        assert np.allclose(c.r_i,np.maximum(c.a_i,c.applied_budget),rtol=0,atol=1e-15)
        c['c_proposed_samples']=[count(x) for x in c.a_i]
        c['d_proposed_samples']=[count(x) for x in c.applied_budget]
        c['actual_samples']=raw.selected_samples.to_numpy()
        assert np.array_equal(c.actual_samples,np.maximum(c.c_proposed_samples,c.d_proposed_samples))
        assert np.array_equal(c.actual_samples,c.selected_sd_count)
        assert np.array_equal(c.sd_upload_bytes,c.actual_samples*131072)
        c['policy']=policy
        keep=['policy','round','client_id','a_i','applied_budget','r_i','c_proposed_samples','d_proposed_samples','actual_samples','sd_upload_bytes']
        clients.append(c[keep])
        a=c.groupby('round')[['c_proposed_samples','d_proposed_samples','actual_samples']].sum().reset_index()
        assert np.array_equal(a.actual_samples,t.selected_samples)
        assert np.array_equal(a.actual_samples*131072,t.sd_upload_bytes)
        a['policy']=policy
        for prefix in ('c_proposed','d_proposed','actual'):
            a[prefix+'_GB']=a[prefix+'_samples']*131072/1e9
            a[prefix+'_ratio']=a[prefix+'_samples']/30000
        tables.append(a)
        summary.append(dict(policy=policy,**{prefix+'_total_GB':float(a[prefix+'_GB'].sum()) for prefix in ('c_proposed','d_proposed','actual')},
            **{prefix+'_R100_GB':float(a[prefix+'_GB'].iloc[-1]) for prefix in ('c_proposed','d_proposed','actual')}))
    allround=pd.concat(tables,ignore_index=True);allround.to_csv(OUT/'by_policy_round.csv',index=False)
    pd.concat(clients,ignore_index=True).to_csv(OUT/'by_policy_client_round.csv',index=False)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            p=OUT/(name+'.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');artifacts[p.name]=sha(p)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.3))
    for color,a in zip(COLORS,tables):ax.plot(a['round'],a.actual_GB,label='max(C,'+a.policy.iloc[0]+')',color=color,lw=2)
    ax.set(xlabel='Round',ylabel='Actual SD upload (GB / round)',xlim=(1,100),ylim=(0,4.1),title='Actual SD transmission | seed42, 10 clients, 100 rounds')
    ax.grid(alpha=.2);ax.legend(ncol=2)
    ax.secondary_yaxis('right',functions=(lambda x:x/3.93216*100,lambda x:x*3.93216/100)).set_ylabel('Fraction of full SD (%)')
    save(fig,'actual_sd_upload_vs_round')
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharex=True,sharey=True)
    for ax,a,s in zip(axes.flat,tables,summary):
        ax.plot(a['round'],a.c_proposed_GB,color='#2475ba',label='C proposal',lw=2)
        ax.plot(a['round'],a.d_proposed_GB,color='#e28a26',label=a.policy.iloc[0]+' proposal',lw=2,ls='--')
        ax.plot(a['round'],a.actual_GB,color='#202b33',label='Actual: client-wise max',lw=1.8,ls=':')
        ax.set(title='max(C,'+a.policy.iloc[0]+')',xlabel='Round',ylabel='SD upload (GB / round)',ylim=(0,4.1),xlim=(1,100))
        ax.grid(alpha=.2);ax.legend(fontsize=9)
        ax.text(.98,.97,f"100R totals (GB)\nC: {s['c_proposed_total_GB']:.2f}\nD: {s['d_proposed_total_GB']:.2f}\nActual: {s['actual_total_GB']:.2f}",transform=ax.transAxes,ha='right',va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
    fig.suptitle('Applied C / D proposals vs actual SD | each proposal uses batch-wise ceil(B * factor)',fontsize=14)
    save(fig,'c_d_actual_components')
    fig,axes=plt.subplots(1,2,figsize=(14,5),sharex=True,sharey=True)
    for color,a in zip(COLORS,tables):
        for ax,prefix in zip(axes,('c_proposed','d_proposed')):
            ax.plot(a['round'],a[prefix+'_GB'],label=a.policy.iloc[0]+' run',color=color,lw=2)
    for ax,title in zip(axes,('C proposals within each learned run','D0 / D1 / D2 / D3 proposals')):
        ax.set(title=title,xlabel='Round',ylabel='Proposed SD upload (GB / round)',ylim=(0,4.1),xlim=(1,100));ax.grid(alpha=.2);ax.legend(fontsize=9)
    save(fig,'c_and_d_proposals_comparison')
    for p,h in inputs.items():assert sha(Path(p))==h
    result=dict(status='passed',inputs=inputs,artifacts=artifacts,summary=summary,
        scope='SD activation upload only; gradient/model/labels excluded; GB=1e9 bytes; full3.93216GB/round',
        proposal_definition='Current-round applied a_i and applied D budget, each converted by23*ceil128r+ceil56r per Client; NOT next-round raw updates',
        interpretation='Derived proposals within each max run, not standalone-C/D training results. C differs across runs because feedback differs. Sum of Client-wise maxima, not max of totals.',
        verification='All4000 Client-rounds: actual selected=max(C proposed selected,D proposed selected); all400 round payloads match original logs exactly',
        source_sha256=sha(Path(__file__)))
    (OUT/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()

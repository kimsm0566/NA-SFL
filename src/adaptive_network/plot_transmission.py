"""Read-only round-level SD payload plots for completed matched-network runs."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC=Path('/workspace/HSFL/src')
INPUT=SRC/'results/20261118_adaptive_sd_network'
NAME='20261119_adaptive_sd_transmission_plots'
LABELS={'A':'Full SD','B':'Fixed 20% Mix80','C':'Time balancing only','D':'Global budget only',
        'E':'Adaptive Mix80','F':'Adaptive Entropy-only','G':'Adaptive Random-only'}
COLORS=dict(zip('ABCDEFG',plt.get_cmap('tab10').colors[:7]))
STYLES={'A':'-','B':'--','C':'-','D':'-','E':'-','F':'--','G':':' }
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists(),'fresh output only'
    assert json.loads((INPUT/'status.json').read_text())['status']=='completed'
    paths={k:INPUT/'main'/k/'sd_transmission_per_round.csv' for k in LABELS}
    before={str(p.relative_to(SRC)):sha(p) for p in paths.values()}
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    (root/'source').mkdir();shutil.copyfile(__file__,root/'source'/Path(__file__).name)
    data={};rows=[]
    for key,p in paths.items():
        a=pd.read_csv(p,float_precision='round_trip');assert a['round'].tolist()==list(range(1,21))
        assert (a.original_samples==30000).all() and (a.sd_upload_bytes==a.selected_samples*131072).all()
        assert (a.gradient_download_bytes==a.sd_upload_bytes).all()
        assert np.allclose(a.actual_sd_ratio,a.selected_samples/a.original_samples)
        data[key]=a
        for row in a.to_dict('records'):
            rows.append(dict(method=key,label=LABELS[key],round=row['round'],selected_samples=row['selected_samples'],
                original_samples=row['original_samples'],sd_upload_bytes=row['sd_upload_bytes'],sd_upload_GB=row['sd_upload_bytes']/1e9,
                actual_selected_percent=100*row['actual_sd_ratio'],gradient_download_bytes=row['gradient_download_bytes'],
                model_upload_bytes=row['model_upload_bytes'],model_broadcast_bytes=row['model_broadcast_bytes'],
                bidirectional_tensor_payload_bytes=row['sd_upload_bytes']+row['gradient_download_bytes']+row['model_upload_bytes']+row['model_broadcast_bytes']))
    pd.DataFrame(rows).to_csv(root/'round_transmission_all_methods.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
    artifacts={}
    def save(fig,name):
        artifacts[name]={}
        for ext in ('png','pdf'):
            p=root/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');artifacts[name][ext]={'path':p.name,'sha256':sha(p)}
        plt.close(fig)
    def decorate(ax,ylabel):
        ax.set(xlim=(.7,20.3),xticks=[1,5,10,15,20],xlabel='Round',ylabel=ylabel)
        ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig,axes=plt.subplots(1,2,figsize=(14.5,5.7))
    for key,a in data.items():
        kw=dict(color=COLORS[key],linestyle=STYLES[key],lw=2 if key in 'AE' else 1.7,marker='o',markersize=3)
        axes[0].plot(a['round'],a.sd_upload_bytes/1e9,label=f'{key}  {LABELS[key]}',**kw)
        axes[1].plot(a['round'],100*a.actual_sd_ratio,**kw)
    decorate(axes[0],'SD upload per round (GB, decimal)');decorate(axes[1],'Actually transmitted samples (%)')
    axes[0].set_title('SD upload payload');axes[1].set_title('Actual SD transmission ratio');axes[1].set_ylim(0,105)
    fig.suptitle('Round-by-round SD transmission | ResNet18, 10 clients, Dirichlet 0.1',fontsize=15,fontweight='bold',y=1.02)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.06),ncol=4,frameon=False,fontsize=9)
    fig.text(.5,-.095,'All 10 clients summed. Round 1: full warm-up. SD tensor only; excludes labels, gradients and model exchange.\nGradient tensor bytes equal SD bytes. E/F/G may overlap. One seed (42), 20 rounds.',ha='center',fontsize=9,color='#555555')
    fig.tight_layout();save(fig,'sd_transmission_comparison')
    fig,axes=plt.subplots(2,4,figsize=(17,8.4),sharex=True,sharey=True)
    for ax,(key,a) in zip(axes.flat,data.items()):
        y=a.sd_upload_bytes/1e9
        ax.fill_between(a['round'],0,y,color=COLORS[key],alpha=.12)
        ax.plot(a['round'],y,color=COLORS[key],lw=2,marker='o',markersize=3)
        ax.axhline(3.93216,color='#9ca3af',ls=':',lw=1)
        decorate(ax,'SD upload (GB)');ax.set_ylim(0,4.35);ax.set_title(f'{key}  {LABELS[key]}',fontsize=11)
        ax.text(.97,.79,f'R20: {y.iloc[-1]:.3f} GB\n{100*a.actual_sd_ratio.iloc[-1]:.1f}% of full SD',ha='right',va='top',transform=ax.transAxes,fontsize=9,
            bbox=dict(boxstyle='round,pad=.35',facecolor='white',edgecolor='#dddddd',alpha=.9))
        ax.tick_params(labelbottom=True,labelleft=True)
    axes.flat[-1].axis('off');axes.flat[-1].text(.05,.8,'Common scale in all panels\n\nFull SD: 3.932 GB / round\n30,000 original samples / round\n\nR1: 100% warm-up\nR2: time factors may change\nR3+: global budget may change\n\n1 GB = 1,000,000,000 bytes\nGradient bytes = SD bytes',va='top',fontsize=11,linespacing=1.5)
    fig.suptitle('Each method: SD upload by round (sum over all 10 clients)',fontsize=16,fontweight='bold',y=1.01)
    fig.tight_layout();save(fig,'sd_transmission_per_method')
    summary=[]
    for key,a in data.items():
        summary.append(dict(method=key,label=LABELS[key],total_sd_GB=float(a.sd_upload_bytes.sum()/1e9),
            final_sd_GB=float(a.sd_upload_bytes.iloc[-1]/1e9),final_percent=float(100*a.actual_sd_ratio.iloc[-1]),
            overall_reduction_percent=float(100*(1-a.selected_samples.sum()/600000))))
    assert before=={str(p.relative_to(SRC)):sha(p) for p in paths.values()}
    dump(root/'manifest.json',dict(status='completed',inputs=before,source_sha256=sha(root/'source'/Path(__file__).name),artifacts=artifacts,
        summary=summary,scope='SD activation tensor upload; sum over10clients eachround; decimalGB; label/gradient/model exchange excluded',
        gradient_download_bytes_equal_sd_upload=True,original_inputs_preserved=True,new_training_or_evaluation=False))
    print(json.dumps(dict(status='completed',root=str(root),summary=summary)),flush=True)
if __name__=='__main__':main()

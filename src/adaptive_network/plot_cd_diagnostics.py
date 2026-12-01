"""Read-only C representative resource timeline and D roundwise loss diagnostics."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
SRC=Path('/workspace/HSFL/src');BASE=SRC/'results/20261118_adaptive_sd_network';NAME='20261119_adaptive_sd_cd_diagnostics'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists()
    assert read(BASE/'status.json')['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True);(root/'source').mkdir()
    shutil.copyfile(__file__,root/'source'/Path(__file__).name)
    before={};artifacts={}
    def keep(p):before[str(p.relative_to(SRC))]=sha(p);return p
    def save(fig,name):
        artifacts[name]={}
        for ext in ('png','pdf'):
            p=root/(name+'.'+ext);fig.savefig(p,dpi=180,bbox_inches='tight');artifacts[name][ext]=dict(path=p.name,sha256=sha(p))
        plt.close(fig)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','savefig.facecolor':'white'})
    c=BASE/'main/C';manifest=read(keep(c/'standard_plots/four_plot_manifest.json'));rid=manifest['representative_round']['round']
    control=pd.read_csv(keep(c/'controller_rounds.csv'));sys=pd.read_csv(keep(c/'system_rounds.csv'))
    fig,axes=plt.subplots(2,1,figsize=(15,11.8))
    palette={'Client compute':'#269c8b','SD upload':'#4b91d1','Queue wait':'#e15759','Server service':'#e5a12c','Gradient download':'#9366b4','Round barrier wait':'#eceff3'}
    rows=[];stats=[]
    for ax,round_id in zip(axes,(1,rid)):
        jobs=read(keep(c/'rounds'/f'{round_id:02d}'/'jobs.json'));h=max(j['client_complete_s'] for j in jobs)
        ownc=control[control['round']==round_id].set_index('client_id');s=sys[sys['round']==round_id].iloc[0]
        end_times=[]
        for cid in range(10):
            own=[j for j in jobs if j['client_id']==cid];finish=max(j['client_complete_s'] for j in own);end_times.append(finish)
            ax.broken_barh([(0,h)],(cid-.29,.58),facecolors='#f7f8fa',edgecolors='none')
            segments={key:[] for key in palette if key!='Round barrier wait'}
            for j in own:
                segments['Client compute'] += [(j['client_forward_start_s'],j['activation_ready_s']-j['client_forward_start_s']),
                    (j['client_backward_start_s'],j['client_complete_s']-j['client_backward_start_s'])]
                segments['SD upload'].append((j['sd_send_start_s'],j['sd_receive_complete_s']-j['sd_send_start_s']))
                segments['Queue wait'].append((j['sd_receive_complete_s'],j['server_start_s']-j['sd_receive_complete_s']))
                segments['Server service'].append((j['server_start_s'],j['server_end_s']-j['server_start_s']))
                segments['Gradient download'].append((j['server_end_s'],j['gradient_received_s']-j['server_end_s']))
                rows.append(dict(round=round_id,client_id=cid,batch=j['local_batch_index'],compute_start=j['client_forward_start_s'],sd_received=j['sd_receive_complete_s'],
                    server_start=j['server_start_s'],server_end=j['server_end_s'],gradient_received=j['gradient_received_s'],client_complete=j['client_complete_s']))
            for key,segments_ in segments.items():ax.broken_barh([(a,b) for a,b in segments_ if b>0],(cid-.27,.54),facecolors=palette[key],edgecolors='none')
            if finish<h:ax.broken_barh([(finish,h-finish)],(cid-.27,.54),facecolors=palette['Round barrier wait'],edgecolors='none')
            ax.scatter([j['sd_receive_complete_s'] for j in own],[cid]*len(own),marker='|',s=10,color='#263238',linewidths=.5,zorder=4)
            ax.plot(finish,cid,'o',color='#263238',ms=3,zorder=5);ax.text(finish+h*.009,cid,f'{finish:.1f}s',va='center',fontsize=8,zorder=6)
        ax.broken_barh([(j['server_start_s'],j['server_end_s']-j['server_start_s']) for j in jobs],(10-.27,.54),facecolors=palette['Server service'],edgecolors='none')
        ax.axvline(h,color='#777777',ls=':',lw=.8)
        labels=[f'C{i}  {"slow" if i<3 else "medium" if i<7 else "fast"}  | SD {100*ownc.loc[i,"effective_ratio"]:.1f}%' for i in range(10)]+['Shared Server']
        ax.set(yticks=list(range(11)),yticklabels=labels,xlim=(0,h*1.115),ylim=(10.7,-.8),xlabel='Virtual seconds since round start (panel-specific scale)')
        ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
        title=f'C | Round {round_id}: '+('full warm-up' if round_id==1 else 'representative round (closest to median training duration)')
        ax.set_title(title+f'\nCompletion gap {max(end_times)-min(end_times):.2f}s | horizon {h:.2f}s | Server service idle {100*s.server_idle_fraction:.2f}%',loc='left',fontsize=11,pad=10)
        stats.append(dict(round=round_id,horizon_s=h,completion_gap_s=max(end_times)-min(end_times),completion_by_client_s=end_times,
            actual_sd_percent=ownc.effective_ratio.mul(100).tolist(),mean_queue=float(s.mean_waiting_jobs),server_idle_percent=float(100*s.server_idle_fraction)))
    handles=[Patch(facecolor=color,label=label) for label,color in palette.items()]+[Line2D([],[],color='#263238',marker='|',ls='',label='Full SD received')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.005),ncol=4,frameon=False,fontsize=9)
    fig.suptitle('C: does time balancing bring Client completion times closer?',fontweight='bold',fontsize=16,y=1.01)
    fig.tight_layout(rect=[0,.055,1,1]);fig.text(.5,-.025,'Raw 240 jobs / round. Exact virtual durations; brief Server/Queue intervals may be visually thin.\nClient compute includes Aux; gray = waiting after all 24 local jobs finish. FedAvg/model exchange/Test excluded.',ha='center',fontsize=9,color='#555555')
    save(fig,'c_representative_timeline');pd.DataFrame(rows).to_csv(root/'c_timeline_events.csv',index=False)
    d=BASE/'main/D';acc=pd.read_csv(keep(d/'training_accuracy.csv'));ctrl=pd.read_csv(keep(d/'controller_rounds.csv'))
    loss=[]
    for n in range(1,21):
        jobs=read(keep(d/'rounds'/f'{n:02d}'/'jobs.json'));selected=sum(j['server_samples'] for j in jobs)
        weighted=sum(j['loss']*j['server_samples'] for j in jobs)/selected
        a=acc[acc['round']==n].iloc[0];g=ctrl[ctrl['round']==n]
        loss.append(dict(round=n,server_train_selected_mean_ce=weighted,global_test_mean_ce=float(a.test_loss),
            auxiliary_all_original_mean_ce=float(a.auxiliary_ce),high_entropy_fraction=float(g.high_entropy_ratio.mean()),
            applied_budget=float(g.b_global.iloc[0]),actual_sd_ratio=selected/30000))
    df=pd.DataFrame(loss);df.to_csv(root/'d_loss_by_round.csv',index=False)
    fig,axes=plt.subplots(2,1,figsize=(11,8.5),sharex=True,gridspec_kw={'height_ratios':[1.6,1]})
    for column,label,color,style in [('global_test_mean_ce','Global Test CE (all 10,000 test samples)','#d94b4b','-'),
        ('server_train_selected_mean_ce','Server train CE (selected SD; sample-weighted)','#3979b7','-'),
        ('auxiliary_all_original_mean_ce','Aux train CE (all 30,000 original visits)','#209a80','--')]:
        axes[0].plot(df['round'],df[column],label=label,color=color,ls=style,lw=2,marker='o',ms=4)
    axes[0].set(ylabel='Mean cross-entropy loss',ylim=(0,None),title='D: round-by-round loss');axes[0].legend(frameon=False,fontsize=9)
    axes[1].plot(df['round'],df.applied_budget*100,label='Applied common budget b_t',color='#8a61ac',lw=2,marker='o',ms=4)
    axes[1].plot(df['round'],df.high_entropy_fraction*100,label='High-entropy fraction p_t (used for next budget)',color='#e19c27',lw=2,marker='s',ms=3)
    axes[1].set(ylabel='Percent (%)',xlabel='Round',ylim=(0,105),title='Actual feedback signal: Aux normalized entropy, not Test loss')
    axes[1].legend(frameon=False,fontsize=9)
    for ax in axes:ax.set(xlim=(.7,20.3),xticks=[1,5,10,15,20]);ax.grid(alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('D: Global budget only | ResNet18 / CIFAR10 / Dirichlet 0.1 / seed42',fontsize=13,fontweight='bold',y=1.01)
    fig.tight_layout();fig.text(.5,-.025,'Budget starts at R3 from the previous round. Different loss populations/models: absolute levels are not directly comparable.\nNo extra training or evaluation; losses and entropy statistics are from saved records.',ha='center',fontsize=9,color='#555555')
    save(fig,'d_loss_vs_round')
    assert all(sha(SRC/p)==h for p,h in before.items())
    dump(root/'manifest.json',dict(status='completed',artifacts=artifacts,inputs=before,source_sha256=sha(root/'source'/Path(__file__).name),
        c_representative_selection=manifest['representative_round'],c_timeline_stats=stats,d_first=loss[0],d_last=loss[-1],
        server_train_loss_definition='sum(batch mean CE * selected samples)/sum(selected samples); online pre-step predictions',
        no_new_training_or_evaluation=True,original_inputs_preserved=True))
    print(json.dumps(dict(status='completed',root=str(root),c=stats,d_first=loss[0],d_last=loss[-1])),flush=True)
if __name__=='__main__':main()

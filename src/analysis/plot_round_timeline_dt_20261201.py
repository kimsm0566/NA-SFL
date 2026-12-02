"""Representative-round timelines (receipt / shared-server service / waiting jobs) for DT-Rand and SplitFed.
Style follows the user's SplitFedV2 round-timeline figure. Virtual (simulated) time from round start.
Usage: python analysis/plot_round_timeline_dt_20261201.py <results_root> <out_dir>"""
import json, sys, statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R=Path(sys.argv[1] if len(sys.argv)>1 else '/workspace/HSFL/src/results');OUT=Path(sys.argv[2] if len(sys.argv)>2 else '.')
DT=R/'20261201_dynamic_deadline_gpu0/main/seed42/DT-Rand-F25'
SF=R/'20261128_nasfl_v2_gpu0/main/seed42/SplitFed'
TIER={**{i:'slow' for i in range(3)},**{i:'medium' for i in range(3,7)},**{i:'fast' for i in range(7,10)}}
COL={'fast':'#257de0','medium':'#00a37a','slow':'#f47230'};MARK={'fast':'^','medium':'s','slow':'^'}
BW={'slow':'10 Mbps','medium':'50 Mbps','fast':'100 Mbps'}

def load(run,rid):
    f=run/'rounds'/f'{rid:03d}'/'events.json'
    if f.stat().st_size:return json.loads(f.read_text())
    # The server-4 copy of the v2 SplitFed raw events is empty (truncated copy). Event times are model-free,
    # so re-simulate them from the frozen v2 system/trace and check against the recorded round time.
    import csv
    from nasfl_v2_20261128.events import simulate
    system=json.loads((run.parents[2]/'inputs/system.json').read_text())
    e=simulate(system,system['round_links'][str(rid)],[1.]*10,[128]*23+[56],False,rid,True)
    recorded=float(list(csv.DictReader(open(run/'round_metrics.csv')))[rid-1]['virtual_round_time'])
    assert abs(e['round_time']-recorded)<1e-6,(rid,e['round_time'],recorded)
    return e

def median_round(run,rounds):
    t={r:load(run,r)['training_time'] for r in rounds};m=statistics.median(t.values())
    return min(t,key=lambda r:(abs(t[r]-m),r))

def deadline_row(rid):
    import csv
    for x in csv.DictReader(open(DT/'deadline.csv')):
        if int(x['round'])==rid:return x

def figure(run,rid,title,path,xmax=None,note=None):
    e=load(run,rid);jobs=[j for j in e['jobs'] if j['server_samples']>0];horizon=e['training_time']
    fig,ax=plt.subplots(3,1,figsize=(11,6.4),dpi=200,sharex=True,gridspec_kw=dict(height_ratios=[3.2,1.1,1.3],hspace=.08))
    a=ax[0];last={}
    for j in jobs:
        tier=TIER[j['client_id']];t=j['sd_receive_complete_s']
        a.plot(t,j['client_id'],MARK[tier],color=COL[tier],ms=3.4,mew=0)
        last[tier]=max(last.get(tier,0),t)
    for tier in ('fast','medium','slow'):
        if tier in last:a.axvline(last[tier],color=COL[tier],lw=.9,alpha=.8)
    a.set_yticks(range(10));a.set_yticklabels([f'C{i}' for i in range(10)]);a.set_ylabel('Client');a.set_ylim(-.7,9.7)
    for i in (2.5,6.5):a.axhline(i,color='#e2e2e2',lw=.8)
    txt='\n'.join(f'Last {t.capitalize()} receipt: {last[t]:.1f} s' for t in ('fast','medium','slow') if t in last)
    a.text(.995,.97,txt,transform=a.transAxes,ha='right',va='top',fontsize=8,
           bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#ccc',lw=.6))
    handles=[Line2D([],[],ls='',marker=MARK[t],color=COL[t],label=f'{t.capitalize()} ({BW[t]}): full payload received') for t in ('fast','medium','slow')]
    a.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.17),ncol=3,fontsize=8,frameon=False)
    b=ax[1]
    for j in jobs:
        tier=TIER[j['client_id']];w=max(j['server_end_s']-j['server_start_s'],horizon/2500)
        b.broken_barh([(j['server_start_s'],w)],(0,1),color=COL[tier],lw=0)
    b.set_yticks([.5]);b.set_yticklabels(['Shared server']);b.set_ylim(0,1);b.set_ylabel('Service')
    busy=e['server_busy_s'];b.text(.995,.9,f'server busy {busy:.1f} s / {horizon:.1f} s ({100*busy/horizon:.1f}%)',transform=b.transAxes,ha='right',va='top',fontsize=7.5)
    c=ax[2];ev=[]
    for j in jobs:ev+= [(j['sd_receive_complete_s'],1),(j['server_start_s'],-1)]
    ev.sort(key=lambda x:(x[0],x[1]));q=0;xs=[0];ys=[0]
    for t,d in ev:xs.append(t);ys.append(q);q+=d;xs.append(t);ys.append(q)
    xs.append(horizon);ys.append(q)
    c.plot(xs,ys,color='#333',lw=.8);c.fill_between(xs,ys,color='#333',alpha=.15,lw=0)
    c.set_ylabel('Waiting jobs');c.set_ylim(0,max(2,max(ys)+1));c.set_xlabel('Time from round start (s, virtual)')
    c.text(.995,.9,f'max queue {max(ys)}, total wait {e["total_server_queue_wait_s"]:.2f} s',transform=c.transAxes,ha='right',va='top',fontsize=7.5)
    agg=e['aggregation']['total_s']
    for x in ax:
        x.set_xlim(0,xmax or horizon*1.02)
        for s in ('top','right'):x.spines[s].set_visible(False)
    sub=f'Recorded training duration {horizon:.1f} s + model upload/broadcast/FedAvg {agg:.1f} s = round {e["round_time"]:.1f} s'
    fig.suptitle(f'{title} | Round {rid}\n{sub}'+(f'\n{note}' if note else ''),fontsize=10,y=1.02 if note else .995)
    fig.savefig(path,bbox_inches='tight',facecolor='white');plt.close(fig)
    return dict(round=rid,training=horizon,round_time=e['round_time'],last=last)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);base='DT-Rand | AL-Med-ETF, ResNet18 cut2, 10 clients, Dirichlet 0.1'
    early=median_round(DT,range(3,78));late=median_round(DT,range(98,101));sf=median_round(SF,range(1,101))
    out={}
    for name,rid in (('early',early),('late',late)):
        d=deadline_row(rid);b=json.loads(d['budgets'])
        note=(f'rho={float(d["planned_rho"]):.3f}, deadline T={float(d["planned_deadline_s"]):.1f} s, '
              f'budgets slow/medium/fast = {100*b[0]:.0f}% / {100*b[3]:.0f}% / {100*b[7]:.0f}%  (round nearest median duration in its rho phase)')
        out[name]=figure(DT,rid,base,OUT/f'timeline_dt_rand_{name}_r{rid:03d}.png',note=note)
    out['splitfed']=figure(SF,sf,'SplitFed (v2, server 3) | ResNet18 cut2, 10 clients, Dirichlet 0.1',OUT/f'timeline_splitfed_r{sf:03d}.png',
        note='100% SD, server gradient returned per batch (coupled)  (round nearest median duration)')
    # Same-axis comparison: receipt panels only.
    fig,ax=plt.subplots(3,1,figsize=(11,5.6),dpi=200,sharex=True)
    for a,(run,rid,lab) in zip(ax,[(SF,sf,'SplitFed'),(DT,early,'DT-Rand rho=2.0'),(DT,late,'DT-Rand rho~1.02')]):
        e=load(run,rid)
        for j in e['jobs']:
            if j['server_samples']:t=TIER[j['client_id']];a.plot(j['sd_receive_complete_s'],j['client_id'],MARK[t],color=COL[t],ms=2.4,mew=0)
        a.axvline(e['round_time'],color='#555',ls='--',lw=.8);a.text(e['round_time'],9.4,f' round end {e["round_time"]:.0f} s',fontsize=7.5,va='top')
        a.set_yticks([1,5,8]);a.set_yticklabels(['slow','medium','fast'],fontsize=8);a.set_ylim(-.7,9.7)
        a.set_title(f'{lab} (round {rid})',loc='left',fontsize=9)
        for s in ('top','right'):a.spines[s].set_visible(False)
    ax[-1].set_xlabel('Time from round start (s, virtual) — same axis');ax[0].set_xlim(0,None)
    fig.suptitle('Full-payload receipt times per client, one representative round each',fontsize=10,x=.01,ha='left')
    fig.tight_layout();fig.savefig(OUT/'timeline_same_axis_comparison.png',bbox_inches='tight',facecolor='white')
    print(json.dumps(out,indent=1))

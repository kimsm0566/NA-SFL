"""Read-only C diagnostics from completed A2/A3/A4; CPU analysis only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path('/workspace/HSFL/src/results/20261128_nasfl_v2_gpu0')
sys.path.insert(0,str(base/'source'))
from nasfl_v2_20261128.events import simulate
out=base/'controller_audit_20261129';out.mkdir(exist_ok=True)
methods=['V2-A2','V2-A3','V2-A4'];frames={};decisions={};extra=[];effects=[];idle=[];last=[]
system=json.loads((base/'inputs/system.json').read_text());colors=['#1b9e77','#d95f02','#7570b3']
for method in methods:
    run=base/'main/seed42'/method
    c=pd.read_csv(run/'client_metrics.csv');d=pd.read_csv(run/'controller_decisions.csv')
    for rid in range(1,101):
        stats=json.loads((run/'rounds'/f'{rid:03d}'/'monitoring.json').read_text())
        for cid,s in enumerate(stats):c.loc[(c['round']==rid)&(c.client_id==cid),'monitor_auxiliary_ce']=s['auxiliary_ce']
    frames[method]=c;decisions[method]=d
    # Split the ambiguous logged time-gate reason using exact historical predictor inputs.
    for rid,g in d.groupby('round'):
        if not g.predicted_round_time_before.notna().any():continue
        g=g.sort_values('client_id');v=g.old_minimum_budget.tolist()
        for _,r in g[g.decision=='recover'].iterrows():v[int(r.client_id)]=r.new_minimum_budget
        eligible=g[g.reason.isin(['gap_ce_safe_and_predicted_global_time_reduces','no_predicted_global_time_reduction_or_other_candidate_selected'])]
        events=json.loads((run/'rounds'/f'{int(rid):03d}'/'events.json').read_text());est=[]
        for cid in range(10):
            jobs=[j for j in events['jobs'] if j['client_id']==cid];vis=sum(j['samples'] for j in jobs)
            est.append((sum(j.get('server_correct',0) for j in jobs)/vis,sum(j['client_ce_correct'] for j in jobs)/vis))
        def predict(vec):return simulate(system,system['round_links'][str(rid)],vec,[128]*23+[56],method=='V2-A4',rid+1,False,estimates=est)['round_time']
        before=predict(v);assert abs(before-g.predicted_round_time_before.iloc[0])<1e-8
        joint=list(v)
        for cid in eligible.client_id:joint[int(cid)]=max(.01,round(joint[int(cid)]-.05,12))
        jt=predict(joint) if len(eligible) else before
        for _,r in eligible.iterrows():
            cid=int(r.client_id);candidate=list(v);candidate[cid]=max(.01,round(candidate[cid]-.05,12));it=predict(candidate)
            category='decrease_selected' if r.decision=='decrease' else ('time_gate_no_gain' if it>=before-1e-9 and jt>=before-1e-9 else 'other_candidate_selected')
            extra.append(dict(method=method,round=int(rid),client_id=cid,decision=r.decision,time_category=category,before_s=before,individual_after_s=it,joint_after_s=jt))
    # Observational, equal five-round before/after monitoring means and controller EMA trial result.
    for _,r in d[d.decision=='decrease'].iterrows():
        t=int(r['round']);cid=int(r.client_id)
        if t+5>100:continue
        g=c[c.client_id==cid];pre=g[g['round'].between(t-4,t)];post=g[g['round'].between(t+1,t+5)]
        nxt=d[(d.client_id==cid)&(d['round']==t+5)].iloc[0]
        rec=dict(method=method,decision_round=t,client_id=cid,old_minimum=r.old_minimum_budget,new_minimum=r.new_minimum_budget,next_decision=nxt.decision,next_reason=nxt.reason)
        for key in ['knowledge_deficit','server_ce','monitor_auxiliary_ce','actual_selected_ratio']:
            a=float(pre[key].mean());b=float(post[key].mean());rec[key+'_before']=a;rec[key+'_after']=b;rec[key+'_delta']=b-a
        rec.update(ema_gap_change=nxt.gap_change,ema_ce_change=nxt.ce_change)
        effects.append(rec)
    for cid,g in c.groupby('client_id'):
        atfull=g[g.actual_selected_ratio>=1-1e-10];tail=g[g['round']>80];tailfull=tail[tail.actual_selected_ratio>=1-1e-10]
        idle.append(dict(method=method,client_id=cid,group=g.network_group.iloc[0],full_rounds=len(atfull),mean_idle_at_full=float(atfull.client_idle_time.mean()) if len(atfull) else None,last20_full_rounds=len(tailfull),last20_idle_at_full=float(tailfull.client_idle_time.mean()) if len(tailfull) else None,last20_completion=float(tail.client_completion_time.mean()),last20_idle=float(tail.client_idle_time.mean())))
        dg=d[(d.client_id==cid)&(d['round']>=52)&(d['round']<=97)]
        last.append(dict(method=method,client_id=cid,group=g.network_group.iloc[0],R100_minimum=float(g.minimum_budget.iloc[-1]),last20_gap=float(tail.knowledge_deficit.mean()),last20_server_ce=float(tail.server_ce.mean()),last20_monitor_aux_ce=float(tail.monitor_auxiliary_ce.mean()),late_decrease=int((dg.decision=='decrease').sum()),late_recover=int((dg.decision=='recover').sum()),late_gap_hold=int((dg.reason=='gap_not_improved_or_small').sum()),late_ce_hold=int((dg.reason=='server_ce_unsafe').sum()),late_time_hold=int((dg.reason=='no_predicted_global_time_reduction_or_other_candidate_selected').sum())))

all_d=pd.concat([d.assign(method=m) for m,d in decisions.items()]);all_c=pd.concat([c.assign(method=m) for m,c in frames.items()])
counts=all_d.groupby(['method','decision']).size().unstack(fill_value=0);counts.to_csv(out/'decision_counts.csv')
reasons=all_d.groupby(['method','decision','reason']).size().rename('count').reset_index();reasons.to_csv(out/'reason_counts.csv',index=False)
windows=all_d[all_d.predicted_round_time_before.notna()];windows.groupby(['method','decision','reason']).size().rename('count').reset_index().to_csv(out/'window_reason_counts.csv',index=False)
all_d.groupby(['method','client_id','decision','reason']).size().rename('count').reset_index().to_csv(out/'per_client_reasons.csv',index=False)
pd.DataFrame(extra).to_csv(out/'time_gate_replay.csv',index=False)
ef=pd.DataFrame(effects);ef.to_csv(out/'decrease_effects.csv',index=False)
pd.DataFrame(idle).to_csv(out/'full_budget_idle.csv',index=False)
pd.DataFrame(last).to_csv(out/'late_client_summary.csv',index=False)
all_c.to_csv(out/'client_trends.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/(name+'.'+ext),dpi=165,bbox_inches='tight')
    plt.close(fig)
for key,ema,title,name in [('knowledge_deficit','ema_knowledge_deficit','Monitoring positive CE gap','fig02_knowledge_deficit'),('server_ce','ema_server_ce','Monitoring Server CE (solid EMA; dotted Aux CE EMA)','fig03_monitor_server_aux_ce')]:
    fig,axs=plt.subplots(2,5,figsize=(17,7),sharex=True)
    for cid,ax in enumerate(axs.flat):
        for color,m in zip(colors,methods):
            c=frames[m];g=c[c.client_id==cid]
            ax.plot(g['round'],g[key],color=color,alpha=.17,lw=.6)
            ax.plot(g['round'],g[ema],color=color,label=m,lw=1.3)
            if key=='server_ce':ax.plot(g['round'],g.monitor_auxiliary_ce.ewm(alpha=.3,adjust=False).mean(),':',color=color,lw=1)
        ax.set_title(f'C{cid} / '+('slow' if cid<3 else 'medium' if cid<7 else 'fast'));ax.set_ylim(bottom=0);ax.set_xlabel('Round')
    axs[0,0].legend(fontsize=8);fig.suptitle(title,y=1.03);save(fig,name)
fig,axs=plt.subplots(1,2,figsize=(14,5))
counts.reindex(columns=['decrease','hold','recover']).plot.bar(stacked=True,ax=axs[0],rot=0,color=['#1b9e77','#bdbdbd','#d95f02']);axs[0].set_title('All 1000 client-round decisions / method')
w=windows.groupby(['method','reason']).size().unstack(fill_value=0);w.plot.bar(stacked=True,ax=axs[1],rot=0);axs[1].set_title('190 completed-window decisions / method');axs[1].legend(fontsize=6,loc='upper left',bbox_to_anchor=(1,1))
save(fig,'fig01_decision_reasons')
fig,axs=plt.subplots(1,3,figsize=(14,4.5))
for ax,key in zip(axs,['knowledge_deficit_delta','server_ce_delta','actual_selected_ratio_delta']):
    arrays=[ef[ef.method==m][key].to_numpy() for m in methods];ax.boxplot(arrays,labels=methods,showmeans=True);ax.axhline(0,color='gray',ls='--');ax.set_title(key.replace('_',' '));ax.set_ylabel('Next 5R mean - preceding 5R mean')
save(fig,'fig04_loss_after_decrease')
idf=pd.DataFrame(idle);fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
for ax,m in zip(axs,methods):
    g=idf[idf.method==m];ax.bar(g.client_id,g.last20_idle_at_full,color=['#b2182b' if i<3 else '#2166ac' if i<7 else '#238b45' for i in g.client_id]);ax.set(title=m,xlabel='Client ID',xticks=range(10));ax.set_ylabel('Mean idle at 100% budget (s), R81-100')
save(fig,'fig05_full_budget_idle')
summary={}
for m in methods:
    e=ef[ef.method==m];l=pd.DataFrame(last);l=l[l.method==m];d=decisions[m]
    summary[m]=dict(decisions=counts.loc[m].to_dict(),window_reasons=w.loc[m].to_dict(),late_reasons=d[d['round'].isin(range(52,98,5))].reason.value_counts().to_dict(),time_gate=pd.DataFrame(extra).query('method == @m').time_category.value_counts().to_dict(),completed_trials=len(e),trials_recovered=int((e.next_decision=='recover').sum()),mean_post_minus_pre={k:float(e[k].mean()) for k in ['knowledge_deficit_delta','server_ce_delta','actual_selected_ratio_delta']},trial_server_ce_increased=int((e.server_ce_delta>0).sum()),R100_minimum_mean=float(l.R100_minimum.mean()),last20_gap=float(l.last20_gap.mean()),last20_server_ce=float(l.last20_server_ce.mean()),last20_aux_ce=float(l.last20_monitor_aux_ce.mean()))
dump=lambda p,v:p.write_text(json.dumps(v,indent=2))
dump(out/'review.json',dict(status='passed',summary=summary,time_predictor_replay_exact=True,decisions_each=1000,completed_window_decisions_each=190,no_new_training_or_inference=True,caveats=['Reasons are first failing gate; recovery combines gap and CE; no independent causal budget-floor conclusion','G is mean per-sample positive gap, not positive difference of mean CE','Monitoring uses pre-update local train features; Test uses post-FedAvg global features','Before/after trial differences are observational, with training progress and changing random monitors','Time gate replay uses only historical observed links and teacher fractions']))
dump(out/'manifest.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name!='manifest.json'})
print(json.dumps(summary,indent=2));print('IDLE',idf[idf.client_id.isin([3,7])].to_string(index=False));print('LATE',pd.DataFrame(last).to_string(index=False))

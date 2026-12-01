"""Training-only monitoring EMA; five-round trials; restoration before decrease."""
import copy

class Controller:
    def __init__(self,n,samples,cfg):
        self.cfg=cfg;self.n=n;self.floor=min(30,samples)/samples
        self.minimum=[1.]*n;self.accepted=[1.]*n;self.trial=[False]*n
        self.ema_gap=[None]*n;self.ema_ce=[None]*n;self.reference_gap=[None]*n;self.reference_ce=[None]*n
        self.valid=[0]*n;self.window_start=3;self.window_time=0.;self.completed=0

    def update(self,rid,stats,global_time,predict):
        assert rid==self.completed+1;self.completed=rid;c=self.cfg
        rows=[];old=list(self.minimum)
        if rid>=3:self.window_time+=global_time
        for i,s in enumerate(stats):
            valid=s['count']>=min(30,s['local_samples'])
            if valid:
                gap=s['gap'];ce=s['server_ce']
                self.ema_gap[i]=gap if self.ema_gap[i] is None else .3*gap+.7*self.ema_gap[i]
                self.ema_ce[i]=ce if self.ema_ce[i] is None else .3*ce+.7*self.ema_ce[i]
                if rid>=3:self.valid[i]+=1
            if rid<=2:
                self.reference_gap[i]=self.ema_gap[i];self.reference_ce[i]=self.ema_ce[i]
            refgap,refce=self.reference_gap[i],self.reference_ce[i]
            dg=(self.ema_gap[i]-refgap)/max(refgap,.01) if refgap is not None and self.ema_gap[i] is not None else None
            dc=(self.ema_ce[i]-refce)/max(refce,.01) if refce is not None and self.ema_ce[i] is not None else None
            rows.append(dict(round=rid,client_id=i,old_minimum_budget=old[i],new_minimum_budget=old[i],
                reference_gap=refgap,current_gap=self.ema_gap[i],gap_change=dg,
                reference_server_ce=refce,current_server_ce=self.ema_ce[i],ce_change=dc,
                observation_missing=not valid,window_start_round=1 if rid<=2 else self.window_start,
                window_end_round=2 if rid<=2 else self.window_start+4,window_elapsed_training_time=self.window_time,
                learning_efficiency=(refce-self.ema_ce[i])/self.window_time if refce is not None and self.window_time>0 else None,
                trial_active=self.trial[i],next_trial_active=self.trial[i],trial_start_round=self.window_start if self.trial[i] else None,
                previous_accepted_budget=self.accepted[i],decision='hold',reason='warmup' if rid<=2 else 'observation_window_incomplete',
                predicted_round_time_before=None,predicted_round_time_after=None))
        if rid<self.window_start+4:return rows
        eligible=[];restored=[]
        for i,r in enumerate(rows):
            if self.valid[i]<5 or r['gap_change'] is None or r['ce_change'] is None:
                r['reason']='insufficient_monitoring';continue
            unsafe=r['gap_change']>.05 or r['ce_change']>.05
            if self.trial[i] and unsafe:
                self.minimum[i]=self.accepted[i];self.trial[i]=False
                r.update(decision='recover',reason='trial_gap_or_server_ce_worsened');restored.append(i);continue
            if self.trial[i]:self.accepted[i]=self.minimum[i];self.trial[i]=False
            if self.minimum[i]<=self.floor+1e-12:r['reason']='monitoring_floor';continue
            if r['ce_change']>.05:r['reason']='server_ce_unsafe';continue
            if not (r['gap_change']<=-.05 or r['current_gap']<=.05):r['reason']='gap_not_improved_or_small';continue
            eligible.append(i)
        # Individual candidates and a joint candidate allow tied bottlenecks to decrease together.
        before=predict(self.minimum);candidates=[]
        for ids in [[i] for i in eligible]+([eligible] if len(eligible)>1 else []):
            proposal=list(self.minimum)
            for i in ids:proposal[i]=max(self.floor,round(proposal[i]-.05,12))
            after=predict(proposal)
            if after<before-1e-9:candidates.append((after,tuple(ids),proposal))
        if candidates:
            after,ids,proposal=min(candidates,key=lambda x:(x[0],x[1]))
            for i in ids:
                self.accepted[i]=self.minimum[i];self.trial[i]=True
                rows[i].update(decision='decrease',reason='gap_ce_safe_and_predicted_global_time_reduces')
            self.minimum=proposal
        else:after=before
        for i,r in enumerate(rows):
            if i in eligible and r['decision']=='hold':r['reason']='no_predicted_global_time_reduction_or_other_candidate_selected'
            r.update(new_minimum_budget=self.minimum[i],predicted_round_time_before=before,predicted_round_time_after=after,
                next_trial_active=self.trial[i],previous_accepted_budget=self.accepted[i])
            self.reference_gap[i]=self.ema_gap[i];self.reference_ce[i]=self.ema_ce[i]
        self.window_start=rid+1;self.window_time=0.;self.valid=[0]*self.n
        return rows

    def state(self):return copy.deepcopy(self.__dict__)

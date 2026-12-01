"""Reuse exact GlobalBudget smoothing; only scope and threshold change."""
from dataclasses import asdict
import numpy as np
from adaptive_sd.controller import Controller as Legacy,GlobalBudget,RoundPlan,clip
from phase_d.otsu import analyze

class Controller:
    def __init__(self,n,cfg,clock='virtual',policy='D0'):
        if policy not in ('D0','D1','D2','D3') or cfg.time_balancing or not cfg.global_reduction:raise ValueError('D-only policy required')
        self.n=n;self.cfg=cfg;self.clock=clock;self.policy=policy;self.completed=0;self.active=None;self.reference=None;self.reference_info=None;self.entropy_stats=None;self.decisions=[]
        self.legacy=Legacy(n,cfg,clock);self.budgets=[GlobalBudget(cfg) for _ in range(n)];self.rates=[1.]*n
    def start_round(self,rid):
        if self.policy=='D0':
            self.active=self.legacy.start_round(rid);return self.active
        if type(rid) is not int or rid!=self.completed+1 or self.active is not None:raise ValueError('round order')
        rates=[1.]*self.n if rid<=2 else list(self.rates)
        self.active=RoundPlan(rid,self.completed,(1.,)*self.n,sum(rates)/self.n,tuple(rates),'mix80');return self.active
    def observe(self,rid,entropies):
        if self.active is None or self.active.round!=rid or self.entropy_stats is not None or set(entropies)!=set(range(self.n)):raise ValueError('round observation causality')
        analyses={i:analyze(entropies[i]) for i in range(self.n)}
        if self.reference is None:
            if rid!=1:raise ValueError('reference must originate at R1')
            self.reference=[analyses[i]['threshold'] for i in range(self.n)]
            self.reference_info=[dict(fallback=analyses[i]['fallback'],separation=analyses[i]['separation']) for i in range(self.n)]
        result=[]
        for i in range(self.n):
            a=analyses[i];threshold=.5 if self.policy in ('D0','D1') else (a['threshold'] if self.policy=='D2' else self.reference[i])
            x=np.asarray(entropies[i],dtype=float);high=int((x>threshold).sum())
            result.append(dict(round=rid,client_id=i,policy=self.policy,threshold=float(threshold),threshold_origin_round=1 if self.policy=='D3' else rid,
                threshold_source='fixed_0.5' if self.policy in ('D0','D1') else ('current_observed_round_otsu' if self.policy=='D2' else 'round1_reference_otsu'),
                high_entropy_count=high,total_sd_count=len(x),high_entropy_ratio=high/len(x),dynamic_otsu_threshold=a['threshold'],reference_threshold=self.reference[i],
                reference_otsu_fallback=self.reference_info[i]['fallback'],reference_otsu_separation=self.reference_info[i]['separation'],
                threshold_fallback_used=bool(a['fallback'] if self.policy=='D2' else self.reference_info[i]['fallback'] if self.policy=='D3' else False),
                **{k:v for k,v in a.items() if k!='threshold'}))
        self.entropy_stats=result;return result
    def finish_round(self,rid,observations):
        if self.active is None or self.active.round!=rid or self.entropy_stats is None or set(observations)!=set(range(self.n)):raise ValueError('complete current round required')
        for i,o in observations.items():
            if o.clock!=self.clock or o.visits!=self.entropy_stats[i]['total_sd_count'] or o.high_entropy_count!=self.entropy_stats[i]['high_entropy_count']:raise ValueError('entropy/clock mismatch')
        if self.policy=='D0':rows=self.legacy.finish_round(rid,observations)
        else:
            # Use legacy validation independently of actual update values.
            validator=Legacy(self.n,self.cfg,self.clock);validator.active=self.active
            validator.finish_round(rid,observations)
            rows=[];rates=[]
            for i,o in observations.items():
                budget=self.budgets[i].update([o.high_entropy_count/o.visits],rid+1);rates.append(budget['b_applied'])
                rows.append(dict(observed_round=rid,applies_to_round=rid+1,clock=self.clock,client_id=i,high_entropy_ratio=o.high_entropy_count/o.visits,
                    a_previous=1.,a_raw=1.,a_clipped=1.,a_safety_target=1.,a_applied=1.,time_raw=o.completion_time,time_ema=o.completion_time,
                    time_reference=min(x.completion_time for x in observations.values()),a_floor_streak=0,factor_restored=False,rate_floor_streak=0,**budget))
            self.rates=rates
        for row in rows:
            e=self.entropy_stats[row['client_id']]
            row.update(policy=self.policy,threshold=e['threshold'],threshold_origin_round=e['threshold_origin_round'],
                threshold_source=e['threshold_source'],otsu_fallback=e['threshold_fallback_used'],otsu_separation=e['separation'],
                budget_scope='global' if self.policy=='D0' else 'client_specific')
        self.completed=rid;self.active=None;self.entropy_stats=None;self.decisions=rows;return rows

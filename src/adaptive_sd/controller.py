"""Model-free controller state. Only completed round t can plan round t+1."""
from dataclasses import asdict,dataclass,replace
import math

VARIANTS={'A':(False,False,'mix80',1.),'B':(False,False,'mix80',.2),
          'C':(True,False,'mix80',1.),'D':(False,True,'mix80',1.),
          'E':(True,True,'mix80',1.),'F':(True,True,'entropy_only',1.),
          'G':(True,True,'random_only',1.)}

def clip(x,lo,hi):return min(max(x,lo),hi)

@dataclass(frozen=True)
class Settings:
    adaptive_sd_enabled:bool=True
    profiling_rounds:int=1
    budget_start_round:int=3
    selection_policy:str='mix80'
    entropy_fraction:float=.8
    entropy_threshold:float=.5
    rho:float=.2
    b_min:float=.2
    r_min:float=.1
    a_min:float=.1
    time_balance_eta:float=.5
    budget_ema_alpha:float=.3
    time_ema_alpha:float=1.
    max_budget_change_per_round:float=.1
    max_a_change_per_round:float=.1
    allow_budget_recovery:bool=True
    allow_factor_recovery:bool=False
    factor_recovery_step:float=.05
    factor_recovery_tolerance:float=.02
    factor_recovery_patience:int=3
    time_balancing:bool=True
    global_reduction:bool=True
    fixed_ratio:float=.2
    server_gradient_enabled:bool=True
    backbone_aux_loss_enabled:bool=False

    def __post_init__(self):
        for name in ('adaptive_sd_enabled','allow_budget_recovery','allow_factor_recovery','time_balancing','global_reduction','server_gradient_enabled','backbone_aux_loss_enabled'):
            if type(getattr(self,name)) is not bool:raise ValueError('boolean required: '+name)
        for name in ('profiling_rounds','budget_start_round','factor_recovery_patience'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:raise ValueError(name)
        if self.budget_start_round<=self.profiling_rounds:raise ValueError('budget must start after profiling')
        if self.selection_policy not in ('mix80','entropy_only','random_only'):raise ValueError('selection_policy')
        for name in ('entropy_fraction','entropy_threshold','rho','b_min','r_min','a_min','budget_ema_alpha','time_ema_alpha','max_budget_change_per_round','max_a_change_per_round','factor_recovery_step','factor_recovery_tolerance','fixed_ratio'):
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1:raise ValueError(name)
        if min(self.b_min,self.r_min,self.a_min,self.budget_ema_alpha,self.time_ema_alpha,self.fixed_ratio)<=0:raise ValueError('positive floors/EMA required')
        if not isinstance(self.time_balance_eta,(int,float)) or isinstance(self.time_balance_eta,bool) or not math.isfinite(self.time_balance_eta) or self.time_balance_eta<=0:raise ValueError('eta')
        if not self.server_gradient_enabled or self.backbone_aux_loss_enabled:raise ValueError('gradient path must remain unchanged')

    def variant(self,name):
        if name not in VARIANTS:raise ValueError('variant A..G required')
        time,budget,policy,fixed=VARIANTS[name]
        return replace(self,time_balancing=time,global_reduction=budget,selection_policy=policy,fixed_ratio=fixed)

@dataclass(frozen=True)
class RoundPlan:
    round:int
    observed_through_round:int
    a:tuple
    b:float
    rates:tuple
    policy:str

@dataclass(frozen=True)
class Observation:
    visits:int
    entropy_sum:float
    high_entropy_count:int
    completion_time:float
    queue_wait:float
    clock:str='wall'

class TimeBalancer:
    """Default reproduces multiplicative update plus explicit optional guards."""
    def __init__(self,n,cfg):
        self.cfg=cfg;self.a=[1.]*n;self.ema=None;self.floor_streak=[0]*n

    def update(self,times,rate_floor_streak):
        c=self.cfg
        ema=list(times) if self.ema is None else [c.time_ema_alpha*t+(1-c.time_ema_alpha)*e for t,e in zip(times,self.ema)]
        ref=min(ema);rows=[];next_a=[]
        for cid,(current,value) in enumerate(zip(self.a,ema)):
            raw=current*(ref/value)**c.time_balance_eta
            bounded=clip(raw,c.a_min,1.)
            restore=bool(c.allow_factor_recovery and rate_floor_streak[cid]>=c.factor_recovery_patience and value<=ref*(1+c.factor_recovery_tolerance) and current<1)
            if restore:bounded=clip(current+c.factor_recovery_step,c.a_min,1.)
            applied=clip(bounded,max(c.a_min,current-c.max_a_change_per_round),min(1.,current+c.max_a_change_per_round))
            next_a.append(applied)
            self.floor_streak[cid]=self.floor_streak[cid]+1 if applied<=c.a_min+1e-12 else 0
            rows.append(dict(client_id=cid,time_raw=times[cid],time_ema=value,time_reference=ref,a_previous=current,a_raw=raw,
                a_clipped=clip(raw,c.a_min,1.),a_safety_target=bounded,a_applied=applied,a_floor_streak=self.floor_streak[cid],factor_restored=restore))
        self.a=next_a;self.ema=ema
        return rows

class GlobalBudget:
    def __init__(self,cfg):self.cfg=cfg;self.b=1.;self.ema=None
    def update(self,ratios,next_round):
        c=self.cfg;raw=sum(ratios)/len(ratios)+c.rho
        active=next_round>=c.budget_start_round
        # Pre-activation measurements are logged but do not seed a hidden EMA.
        ema=(raw if self.ema is None else c.budget_ema_alpha*raw+(1-c.budget_ema_alpha)*self.ema) if active else None
        bounded=clip(ema,c.b_min,1.) if active else 1.
        applied=clip(bounded,max(c.b_min,self.b-c.max_budget_change_per_round),min(1.,self.b+c.max_budget_change_per_round)) if active else 1.
        if active and not c.allow_budget_recovery:applied=min(self.b,applied)
        row=dict(b_previous=self.b,b_raw=raw,b_ema=ema,b_clipped=bounded,b_applied=applied,budget_active=active)
        if active:self.ema=ema
        self.b=applied
        return row

class Controller:
    def __init__(self,n,cfg,clock='wall'):
        if type(n) is not int or n<1 or clock not in ('wall','virtual'):raise ValueError('invalid controller size/clock')
        self.n=n;self.cfg=cfg;self.clock=clock;self.completed=0;self.active=None
        self.time=TimeBalancer(n,cfg);self.budget=GlobalBudget(cfg);self.rate_floor_streak=[0]*n

    def start_round(self,rid):
        if type(rid) is not int or rid!=self.completed+1 or self.active is not None:raise ValueError('round order or unfinished round')
        c=self.cfg;profile=rid<=c.profiling_rounds
        if profile:a=[1.]*self.n;b=1.;rates=[1.]*self.n
        elif not c.adaptive_sd_enabled:a=[1.]*self.n;b=c.fixed_ratio;rates=[c.fixed_ratio]*self.n
        else:
            a=list(self.time.a) if c.time_balancing else [1.]*self.n
            b=self.budget.b if c.global_reduction else c.fixed_ratio
            rates=[clip(b*x,c.r_min,1.) for x in a]
        self.active=RoundPlan(rid,self.completed,tuple(a),b,tuple(rates),c.selection_policy)
        return self.active

    def finish_round(self,rid,observations):
        if self.active is None or self.active.round!=rid or set(observations)!=set(range(self.n)):raise ValueError('all clients in current round required')
        times=[];ratios=[]
        for cid in range(self.n):
            o=observations[cid]
            if type(o.visits) is not int or o.visits<1 or type(o.high_entropy_count) is not int or not 0<=o.high_entropy_count<=o.visits:raise ValueError('visit-based entropy counts')
            if o.clock!=self.clock or not all(math.isfinite(v) for v in (o.entropy_sum,o.completion_time,o.queue_wait)) or o.entropy_sum<0 or o.completion_time<=0 or not 0<=o.queue_wait<=o.completion_time+1e-9:raise ValueError('invalid observations or mixed clocks')
            times.append(o.completion_time);ratios.append(o.high_entropy_count/o.visits)
        plan=self.active;c=self.cfg
        self.rate_floor_streak=[v+1 if r<=c.r_min+1e-12 else 0 for v,r in zip(self.rate_floor_streak,plan.rates)]
        time_rows=self.time.update(times,self.rate_floor_streak) if c.adaptive_sd_enabled and c.time_balancing and rid>=c.profiling_rounds else [dict(client_id=i,a_raw=1.,a_clipped=1.,a_applied=1.,a_previous=1.,time_raw=times[i],time_ema=times[i],time_reference=min(times),a_safety_target=1.,a_floor_streak=0,factor_restored=False) for i in range(self.n)]
        budget=self.budget.update(ratios,rid+1) if c.adaptive_sd_enabled and c.global_reduction else dict(b_previous=plan.b,b_raw=None,b_ema=None,b_clipped=c.fixed_ratio,b_applied=c.fixed_ratio,budget_active=False)
        rows=[dict(observed_round=rid,applies_to_round=rid+1,clock=self.clock,high_entropy_ratio=ratios[i],rate_floor_streak=self.rate_floor_streak[i],**time_rows[i],**budget) for i in range(self.n)]
        self.completed=rid;self.active=None
        return rows

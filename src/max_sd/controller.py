"""Keep C and D updates intact; combine their applied factors with max."""
from dataclasses import replace
from adaptive_sd.controller import TimeBalancer,RoundPlan,clip
from phase_d.controller import Controller as BudgetController

class Controller(BudgetController):
    def __init__(self,n,cfg,clock='virtual',policy='D0'):
        if not cfg.time_balancing or not cfg.global_reduction:
            raise ValueError('Both C and D must be enabled')
        super().__init__(n,replace(cfg,time_balancing=False),clock,policy)
        self.time=TimeBalancer(n,cfg)
        self.combination_cfg=cfg
        self.rate_floor_streak=[0]*n

    def start_round(self,rid):
        budget_plan=super().start_round(rid)
        a=tuple(self.time.a) if rid>self.combination_cfg.profiling_rounds else (1.,)*self.n
        budgets=budget_plan.rates
        rates=tuple(clip(max(x,b),self.combination_cfg.r_min,1.) for x,b in zip(a,budgets))
        self.active=RoundPlan(rid,budget_plan.observed_through_round,a,budget_plan.b,rates,'mix80')
        self.applied_budgets=tuple(budgets)
        return self.active

    def finish_round(self,rid,observations):
        if self.active is None or self.active.round!=rid:raise ValueError('round order')
        plan=self.active
        rows=super().finish_round(rid,observations)
        cfg=self.combination_cfg
        self.rate_floor_streak=[v+1 if r<=cfg.r_min+1e-12 else 0 for v,r in zip(self.rate_floor_streak,plan.rates)]
        updates=self.time.update([observations[i].completion_time for i in range(self.n)],self.rate_floor_streak)
        for row in rows:
            i=row['client_id'];row.update(updates[i])
            next_budget=self.legacy.budget.b if self.policy=='D0' else self.rates[i]
            row.update(combination='max',applied_time_factor=plan.a[i],applied_learning_budget=self.applied_budgets[i],
                applied_transmission_ratio=plan.rates[i],next_transmission_ratio=max(self.time.a[i],next_budget),
                rate_floor_streak=self.rate_floor_streak[i])
        return rows

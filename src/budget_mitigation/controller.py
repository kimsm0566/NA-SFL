"""Only resolve applied budgets; underlying C and per-Client D1 stay intact."""
from adaptive_sd.controller import RoundPlan,clip
from max_sd.controller import Controller as Maximum

METHODS=('B0','B1','B2','MAX','CAP15','CAP10')
CAPS={'CAP15':.15,'CAP10':.1}

class Controller(Maximum):
    def __init__(self,n,cfg,clock='virtual',policy='MAX'):
        if policy not in METHODS:raise ValueError('undefined diagnostic method')
        self.method=policy
        super().__init__(n,cfg,clock,'D1')

    def resolve(self,rid,a,d):
        if rid<=2:return (1.,)*self.n
        out=[]
        for cid,(x,b) in enumerate(zip(a,d)):
            r=1. if self.method=='B0' else x if self.method=='B1' else b if self.method=='B2' else max(x,b)
            if self.method in CAPS and cid<3:r=min(r,CAPS[self.method])
            out.append(clip(r,.1,1.))
        return tuple(out)

    def start_round(self,rid):
        p=super().start_round(rid)
        rates=self.resolve(rid,p.a,self.applied_budgets)
        self.active=RoundPlan(rid,p.observed_through_round,p.a,p.b,rates,'mix80')
        return self.active

    def finish_round(self,rid,observations):
        p=self.active
        rows=super().finish_round(rid,observations)
        next_rates=self.resolve(rid+1,self.time.a,self.rates)
        for row in rows:
            i=row['client_id'];cap=CAPS.get(self.method) if i<3 and rid>=3 else None
            row.update(experiment=self.method,max_proposed_budget=max(p.a[i],self.applied_budgets[i]),
                applied_cap=cap,applied_extra_budget=0.,next_transmission_ratio=next_rates[i],
                applied_policy='full_warmup' if rid<=2 else 'full' if self.method=='B0' else 'C_only' if self.method=='B1' else 'D1_only' if self.method=='B2' else 'max_with_slow_cap' if cap is not None else 'max')
        return rows

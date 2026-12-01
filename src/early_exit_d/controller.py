from adaptive_sd.controller import RoundPlan, clip
from max_sd.controller import Controller as Maximum


class AppliedBudget:
    """EMA from previous applied d, exactly as specified by the user."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.b = 1.

    def update(self, ratios, next_round):
        assert len(ratios) == 1 and 0 <= ratios[0] <= 1
        raw = float(ratios[0])
        active = next_round >= self.cfg.budget_start_round
        ema = .7*self.b + .3*raw if active else None
        bounded = clip(ema, 0., 1.) if active else 1.
        applied = clip(bounded, max(0., self.b-.1), min(1., self.b+.1)) if active else 1.
        result = dict(b_previous=self.b, b_raw=raw, b_ema=ema,
                      b_clipped=bounded, b_applied=applied, budget_active=active)
        self.b = applied
        return result


class Controller(Maximum):
    def __init__(self, n, cfg, clock='virtual', policy='A1'):
        if policy not in ('A0', 'A1', 'A2'):
            raise ValueError('A0/A1/A2 required')
        self.method = policy
        super().__init__(n, cfg, clock, 'D1')
        if policy != 'A0':
            self.budgets = [AppliedBudget(cfg) for _ in range(n)]

    def start_round(self, rid):
        p = super().start_round(rid)
        self.active = RoundPlan(p.round, p.observed_through_round, p.a, p.b,
                                p.rates, 'entropy_only' if self.method == 'A2' else 'mix80')
        return self.active

    def finish_round(self, rid, observations):
        rows = super().finish_round(rid, observations)
        for row in rows:
            row.update(experiment=self.method, d_floor=.2 if self.method == 'A0' else 0.,
                       d_extra=.2 if self.method == 'A0' else 0.,
                       d_ema_basis='legacy_hidden_ema' if self.method == 'A0' else 'previous_applied_d',
                       final_floor=.1)
        return rows

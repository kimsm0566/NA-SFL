"""Phase-1 alignment ladder. All methods: no Server gradient, full SD, C/D/MKD off.

aux: MLP128 (v2 per-client Aux) | tiny | small | medium | medium_pool2
head: linear (trainable 10-way) | etf (fixed simplex ETF + learnable scale)
aux_fedavg: FedAvg the Aux with the Backbone every round (Aux Adam reset like Backbone)
server_etf: Server fc(512->10) replaced by Linear(512->512)+the SAME fixed ETF
"""
BASE=dict(coupled=False,controller=False,selection='all',mkd=False)
METHODS={
    'AL-A0':dict(BASE,aux='MLP128',head='linear',aux_fedavg=False,server_etf=False),
    'AL-AuxAvg':dict(BASE,aux='MLP128',head='linear',aux_fedavg=True,server_etf=False),
    'AL-Med':dict(BASE,aux='medium',head='linear',aux_fedavg=True,server_etf=False),
    'AL-Med-ETF':dict(BASE,aux='medium',head='etf',aux_fedavg=True,server_etf=True),
    'AL-Tiny-ETF':dict(BASE,aux='tiny',head='etf',aux_fedavg=True,server_etf=True),
    'AL-Small-ETF':dict(BASE,aux='small',head='etf',aux_fedavg=True,server_etf=True),
    'AL-MedP2-ETF':dict(BASE,aux='medium_pool2',head='etf',aux_fedavg=True,server_etf=True),
}
# Phase-2 step 1 (2026-11-30, server 4): fixed SD budget sweep on AL-Med-ETF.
# Only slow clients 0-2 (10 Mbps) get a fixed budget; medium/fast stay at 100%.
# Random selection (monitoring 10% of the budget first, as v2 A2), no controller/slack, no D, no MKD.
# Rounds 1-2 are full-SD warmup (v2 learning.py forces selection='all' there); budgets apply from round 3.
for _r in (50,25,10):
    METHODS[f'FB-S{_r}-Med-ETF']=dict(METHODS['AL-Med-ETF'],selection='random',fixed_budget=[_r/100]*3+[1.]*7)
del _r
# Deadline-matched budget (user-approved 2026-12-01): every tier's SD upload time ~= fast tier's 100% time
# (nominal 10/50/100 Mbps -> slow 10%, medium 50%, fast 100%).
METHODS['FB-EQ-Med-ETF']=dict(METHODS['AL-Med-ETF'],selection='random',fixed_budget=[.1]*3+[.5]*4+[1.]*3)
# Dynamic deadline (user-approved 2026-12-01): see deadline.py. rho floor .25 (fast >= 25%) or .10.
for _sel,_tag in (('random','Rand'),('etf_dist','ETF')):
    for _f,_ftag in ((.25,'F25'),(.10,'F10')):
        METHODS[f'DT-{_tag}-{_ftag}']=dict(METHODS['AL-Med-ETF'],selection=_sel,deadline=dict(floor=_f))
del _sel,_tag,_f,_ftag
ETF=dict(classes=10,dim=512,seed_namespace='simplex_etf_v1',
    # Cosine logits s*<h/|h|, m_k>. s fixed-init, learnable log-scale (FedETF-style
    # learnable temperature). CE floor at s=10: log(1+9exp(-10s/9))~1.4e-4.
    initial_scale=10.,learnable_scale=True)
ALIGNMENT=dict(probe_per_class=100,pool=4,probe_seed_namespace='alignment_probe_v1',
    purpose='Diagnostic only; Test probe never feeds training/controller decisions')

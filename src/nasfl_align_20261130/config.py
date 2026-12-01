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
ETF=dict(classes=10,dim=512,seed_namespace='simplex_etf_v1',
    # Cosine logits s*<h/|h|, m_k>. s fixed-init, learnable log-scale (FedETF-style
    # learnable temperature). CE floor at s=10: log(1+9exp(-10s/9))~1.4e-4.
    initial_scale=10.,learnable_scale=True)
ALIGNMENT=dict(probe_per_class=100,pool=4,probe_seed_namespace='alignment_probe_v1',
    purpose='Diagnostic only; Test probe never feeds training/controller decisions')

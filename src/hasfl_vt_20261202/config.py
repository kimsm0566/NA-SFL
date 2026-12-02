"""HASFL settings. Paper values: gamma=5e-4, I=15. Everything else: v2 (see ASSUMPTIONS.md)."""
from pathlib import Path

V2_INPUTS=Path(__file__).resolve().parents[1]/'results/20261128_nasfl_v2_gpu0/inputs'
CUTS=(1,2,3)                 # ResNet18 stage boundaries: after layer1 / layer2 (= v2 cut2) / layer3
UNITS=('stem+layer1','layer2','layer3','layer4+fc')   # "layers" j of the bound; cut c = units [0,c) on device
SETTINGS=dict(seed=42,clients=10,samples_per_client=3000,
    optimizer='adam',lr=5e-4,weight_decay=5e-4,betas=(.9,.999),eps=1e-8,   # gamma=5e-4 (paper Table I)
    aggregation_interval=15,  # I (paper Table I)
    b_min=1,b_max=64,         # C5 + RBS upper bound used as memory cap (C4 unknown)
    probe_batch=32,           # minibatch used to estimate sigma_j^2, G_j^2, beta
    epsilon_factor=2.,        # epsilon = factor * (variance term at b_i=1 + drift term at L_c=max cut)
    bcd_rel_tol=1e-9,bcd_max_iter=100,newton_tol=1e-9,newton_max_iter=200,dinkelbach_tol=1e-12,
    multistart_b=(1,8,32,64),
    round_visits=30000,       # link trace index advances every 30,000 sample visits (as FedOptima)
    ce_flops_per_sample=120,  # 12NC, C=10 (v2)
    fed_server_colocated=True # r_sf = r_fs = inf (v2 has a single server)
)

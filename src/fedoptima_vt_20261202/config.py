"""FedOptima settings (reference_external/FedOptima hsfl adapter, runtime.py config_record)."""
from pathlib import Path

V2_INPUTS=Path(__file__).resolve().parents[1]/'results/20261128_nasfl_v2_gpu0/inputs'
FEDOPTIMA_ROOT=Path(__file__).resolve().parents[1]/'reference_external/FedOptima'
SETTINGS=dict(seed=42,rounds=100,clients=10,samples_per_client=3000,batch_size=128,
    sizes=[128]*23+[56],                 # one local epoch = 3000 samples, as v2
    round_visits=30000,                  # round = 30,000 completed local sample visits, no global barrier
    optimizer='adam',lr=1e-3,weight_decay=5e-4,
    async_agg=True,sort_algo='counter',act_buffer=1,act_parallel_num=1,
    aggregation_frequency=24,activation_credit=1,
    fedasync=dict(alpha=.9,a=10,b=4),
    persistent_client_optimizer=True,persistent_server_optimizer=True,
    aggregation_flops_per_element=3,     # (1-a)*g + a*l per floating element
    ce_flops_per_sample=120)             # 12NC, C=10 (v2 convention)

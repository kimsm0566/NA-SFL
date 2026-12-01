"""Budget threshold observations from all original pre-step Auxiliary logits."""
import math
from pathlib import Path
import numpy as np
from adaptive_sd.telemetry import measure as legacy_measure
from adaptive_sd.controller import Observation
from adaptive_sd.csv_io import append
from phase1_difficulty.train import dump

def measure(out,jobs,plan,settings,clock,controller):
    observations,rows,system=legacy_measure(out,jobs,plan,settings,clock)
    with np.load(Path(out)/'auxiliary_samples'/f'round{plan.round:02d}.npz') as raw:
        norm=np.clip(raw['entropy'].astype(float)/math.log(10),0,1);cids=raw['client_id'].copy()
    stats=controller.observe(plan.round,{i:norm[cids==i] for i in range(10)})
    for row in rows:
        i=row['client_id'];s=stats[i];old=observations[i]
        observations[i]=Observation(old.visits,old.entropy_sum,s['high_entropy_count'],old.completion_time,old.queue_wait,clock)
        row.update(entropy_threshold=s['threshold'],high_entropy_count=s['high_entropy_count'],high_entropy_ratio=s['high_entropy_ratio'],
            applied_budget=plan.rates[i],budget_scope='global' if controller.policy=='D0' else 'client_specific',
            policy=controller.policy,otsu_threshold=s['dynamic_otsu_threshold'],reference_threshold=s['reference_threshold'],
            otsu_separation=s['separation'],otsu_fallback=s['threshold_fallback_used'],dynamic_otsu_fallback=s['fallback'],weak_or_unimodal=s['weak_or_unimodal'])
    directory=Path(out)/'entropy';directory.mkdir(exist_ok=True)
    dump(directory/f'round{plan.round:02d}.json',dict(observed_round=plan.round,used_for_budget_round=plan.round+1,bins=256,range=[0,1],clients=stats))
    append(Path(out)/'entropy_rounds.csv',[{k:v for k,v in s.items() if k!='histogram'} for s in stats])
    return observations,rows,system
